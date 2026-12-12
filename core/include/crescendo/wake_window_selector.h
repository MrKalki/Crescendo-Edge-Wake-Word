#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "crescendo_config.h"

namespace crescendo {

// Selects one exact, contiguous PCM16 view of an already sealed candidate.
// The only scratch is a 30-block acoustic envelope on the caller's stack.
struct WakeWindowSelection {
    int start = 0;
    int end = 0;
    float local_background = 0.0f;
    float peak_foreground = 0.0f;
    float activity_threshold = 0.0f;
    bool protected_weak_onset = false;
    bool valid = false;
};

template <typename ReadSample>
WakeWindowSelection select_wake_window(int samples, int trigger_offset,
                                        ReadSample read_sample) {
    WakeWindowSelection out{};
    constexpr int kBlock = kAudioBlockSamples;  // 50 ms at 16 kHz
    constexpr int kMaxBlocks = 30;               // 1.50 s raw capture
    constexpr int kOrdinarySamples = 12000;      // 750 ms
    constexpr int kProtectedSamples = 13600;     // 850 ms, only for nearby onset
    constexpr int kLeadSamples = 800;            // 50 ms before first activity
    constexpr int kMaximumGapBlocks = 2;        // merge up to 100 ms valleys
    if (samples < kOrdinarySamples || samples > kMaxBlocks * kBlock) return out;

    const int blocks = (samples + kBlock - 1) / kBlock;
    std::array<float, kMaxBlocks> rms{};
    std::array<float, kMaxBlocks> foreground{};
    float previous_input = 0.0f;
    float previous_output = 0.0f;
    bool filter_ready = false;
    for (int b = 0; b < blocks; ++b) {
        const int begin = b * kBlock;
        const int end = std::min(samples, begin + kBlock);
        double energy = 0.0;
        for (int i = begin; i < end; ++i) {
            const float input = read_sample(i) * (1.0f / 32768.0f);
            if (!filter_ready) {
                previous_input = input;
                filter_ready = true;
            }
            const float value = input - previous_input + 0.98f * previous_output;
            previous_input = input;
            previous_output = value;
            energy += static_cast<double>(value) * value;
        }
        rms[b] = static_cast<float>(std::sqrt(energy / (end - begin) + 1.0e-12));
    }

    // The trigger is the second sustained-active block. Its preceding four
    // blocks are the same local room reference used by the existing selector.
    const int trigger_block = std::clamp(trigger_offset / kBlock, 0, blocks - 1);
    const int background_blocks = std::min({4, trigger_block, blocks});
    if (background_blocks == 0) return out;
    std::array<float, 4> background{};
    for (int i = 0; i < background_blocks; ++i) {
        const float value = rms[i];
        int j = i;
        while (j > 0 && value < background[j - 1]) {
            background[j] = background[j - 1];
            --j;
        }
        background[j] = value;
    }
    const float reference = (background_blocks & 1)
        ? background[background_blocks / 2]
        : 0.5f * (background[background_blocks / 2 - 1] +
                  background[background_blocks / 2]);
    out.local_background = std::max(reference, 1.0e-5f);
    for (int b = 0; b < blocks; ++b) {
        const float energy = rms[b] * rms[b] -
            out.local_background * out.local_background;
        foreground[b] = std::sqrt(std::max(0.0f, energy));
        if (b >= std::max(0, trigger_block - 2)) {
            out.peak_foreground = std::max(out.peak_foreground, foreground[b]);
        }
    }
    if (out.peak_foreground <= 0.0f) return out;
    out.activity_threshold = std::max(0.0012f, 0.20f * out.peak_foreground);

    struct Island { int start; int end; float energy; };
    std::array<Island, kMaxBlocks> islands{};
    int island_count = 0;
    int island_start = -1;
    int last_active = -1;
    int gap = 0;
    float mass = 0.0f;
    auto finish = [&]() {
        if (island_start >= 0) {
            islands[island_count++] = {island_start, last_active, mass};
            island_start = -1;
            last_active = -1;
            gap = 0;
            mass = 0.0f;
        }
    };
    for (int b = 3; b < blocks; ++b) {
        if (foreground[b] >= out.activity_threshold) {
            if (island_start < 0) island_start = b;
            last_active = b;
            gap = 0;
            mass += foreground[b];
        } else if (island_start >= 0 && ++gap > kMaximumGapBlocks) {
            finish();
        }
    }
    finish();
    if (island_count == 0) {
        // Retain the previous deterministic fallback for near-silent traces.
        out.start = std::clamp(trigger_offset - 3200, 0, samples - kOrdinarySamples);
        out.end = std::min(samples, out.start + 15200);
        out.valid = true;
        return out;
    }

    int best = 0;
    for (int i = 1; i < island_count; ++i) {
        if (islands[i].energy > islands[best].energy ||
            (islands[i].energy == islands[best].energy &&
             islands[i].end - islands[i].start >
                 islands[best].end - islands[best].start)) best = i;
    }
    const Island& main = islands[best];
    out.start = std::clamp(main.start * kBlock - kLeadSamples,
                           0, samples - kOrdinarySamples);
    out.end = out.start + kOrdinarySamples;

    // A nearby weak opening can be part of the same word. Include it only
    // when both islands and 50 ms context fit a bounded 850 ms view.
    for (int i = best - 1; i >= 0; --i) {
        const Island& earlier = islands[i];
        const int silence_blocks = main.start - earlier.end - 1;
        if (silence_blocks > 4) break;  // more than 200 ms: unresolved separate island
        if (earlier.energy < 0.03f * main.energy) continue;
        const int protected_start = std::max(0, earlier.start * kBlock - kLeadSamples);
        const int protected_end = std::min(samples, (main.end + 2) * kBlock);
        if (protected_end - protected_start > kProtectedSamples ||
            protected_start + kProtectedSamples > samples) continue;
        out.start = protected_start;
        out.end = protected_start + kProtectedSamples;
        out.protected_weak_onset = true;
        break;
    }
    out.valid = true;
    return out;
}

}  // namespace crescendo
