#include "int8_candidate_model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <initializer_list>
#include <vector>

#ifdef ESP_PLATFORM
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#endif

#include "crescendo_config.h"
#include "int8_candidate_data.h"
#include "joint_fusion_data.h"

namespace crescendo {
namespace {

static_assert(sizeof(float) == 4, "The frozen model uses IEEE-size float32 storage");
static_assert(kChannels == 64 && kMelBands == 24,
              "Re-audit expanding-stem overlap if network dimensions change");
constexpr int kBins = 8;
constexpr int kBaseClasses = 6;
constexpr int kBaseStates = 11;
constexpr float kNegativeInfinity = -1.0e30f;
constexpr std::array<int, 6> kContextTaps = {-16, -8, -4, -2, -1, 0};

// Borrowed, explicitly destructive float-backed inference arena. Unsigned-char
// object-representation access and memcpy avoid signed-char/float aliasing UB.
struct Int8Span {
    unsigned char* bytes = nullptr;
    size_t count = 0;
    void set(size_t i, int8_t v) { std::memcpy(bytes+i, &v, 1); }
    int8_t operator[](size_t i) const { int8_t v; std::memcpy(&v, bytes + i, 1); return v; }
    Int8Span operator+(size_t offset) const { return {bytes + offset, count - offset}; }
    Int8Span data() const { return *this; }
    size_t size() const { return count; }
};
struct Workspace {
    Int8Span current{};
    float* heads = nullptr;
    int maximum_frames = 0;
    bool active = false;
#if !defined(ESP_PLATFORM)
    // Test/backward-compatibility adapter only; absent from the ESP32 build.
    std::vector<float> legacy_arena;
#endif
};
Workspace& workspace() { static Workspace value; return value; }

// Service IDLE1 according to elapsed time. Fixed iteration-count sleeps made
// fast candidates pay more than one hundred milliseconds of forced delay.
// This checkpoint remains outside the numerical path.
inline void cooperative_verification_yield() {
#ifdef ESP_PLATFORM
    static int64_t last_idle_service_us = 0;
    const int64_t now_us = esp_timer_get_time();
    if (last_idle_service_us == 0 ||
        now_us - last_idle_service_us >= 20000) {
        vTaskDelay(1);
        last_idle_service_us = esp_timer_get_time();
    }
#endif
}

int8_t quantize(float value, float scale, uint32_t& saturated) {
    const float transformed = std::nearbyint(value / scale);
    if (transformed > 127.0f) {
        ++saturated;
        return 127;
    }
    if (transformed < -127.0f) {
        ++saturated;
        return -127;
    }
    return static_cast<int8_t>(transformed);
}

float silu_lut(float value) {
    if (value <= -8.0f) return value / (1.0f + std::exp(-value));
    if (value >= 8.0f) return value;
    const float position = (value + 8.0f) * 64.0f;
    const int index = std::clamp(static_cast<int>(position), 0, 1023);
    const float fraction = position - static_cast<float>(index);
    return kI8SiluLut[index] +
           fraction * (kI8SiluLut[index + 1] - kI8SiluLut[index]);
}

bool encode(float* features, int frames, uint32_t& saturated) {
    if (!features || frames < 6) return false;
    Workspace& ws = workspace();
    const size_t input_values = static_cast<size_t>(frames) * kMelBands;
    const Int8Span input{reinterpret_cast<unsigned char*>(features), input_values};
    ws.current = {reinterpret_cast<unsigned char*>(features),
                  static_cast<size_t>(frames) * kChannels};
    // Forward compaction: byte i is written only after float i has been read.
    for (size_t i = 0; i < input_values; ++i) {
        const int8_t q = quantize(features[i], kI8InputScale, saturated);
        std::memcpy(input.bytes + i, &q, 1);
    }
    // Expanding stem: finish all outputs for a row before overwriting its
    // inputs, and walk backwards so earlier causal input rows remain intact.
    std::array<int8_t, kChannels> stem_row{};
    for (int t = frames - 1; t >= 0; --t) {
        for (int out = 0; out < kChannels; ++out) {
            int32_t accumulator = 0;
            for (int kernel = 0; kernel < 5; ++kernel) {
                const int source_t = t - (4 - kernel);
                if (source_t < 0) continue;
                const auto source = input + source_t * kMelBands;
                const int8_t* weight = kI8StemWeight +
                    (out * kMelBands * 5) + kernel;
                for (int mel = 0; mel < kMelBands; ++mel) {
                    accumulator += static_cast<int32_t>(source[mel]) *
                                   static_cast<int32_t>(weight[mel * 5]);
                }
            }
            const float value = silu_lut(
                accumulator * (kI8InputScale * kI8StemScale[out]) +
                kI8StemBias[out]);
            stem_row[out] = quantize(value, kI8ActivationScale[0], saturated);
        }
        std::memcpy(ws.current.bytes + static_cast<size_t>(t) * kChannels,
                    stem_row.data(), stem_row.size());
        cooperative_verification_yield();
    }
    const int dilations[4] = {1, 2, 4, 8};
    const int8_t* dw_weight[4] = {
        kI8Dw0Weight, kI8Dw1Weight, kI8Dw2Weight, kI8Dw3Weight};
    const float* dw_scale[4] = {
        kI8Dw0Scale, kI8Dw1Scale, kI8Dw2Scale, kI8Dw3Scale};
    const float* dw_bias[4] = {
        kI8Dw0Bias, kI8Dw1Bias, kI8Dw2Bias, kI8Dw3Bias};
    const int8_t* pw_weight[4] = {
        kI8Pw0Weight, kI8Pw1Weight, kI8Pw2Weight, kI8Pw3Weight};
    const float* pw_scale[4] = {
        kI8Pw0Scale, kI8Pw1Scale, kI8Pw2Scale, kI8Pw3Scale};
    const float* pw_bias[4] = {
        kI8Pw0Bias, kI8Pw1Bias, kI8Pw2Bias, kI8Pw3Bias};

    // Experimental storage schedule only: identical coefficients, accumulations,
    // quantization and nonlinearities. Visit frames in reverse so all causal
    // source rows retain their original values until their last reader.
    std::array<int8_t, kChannels> depthwise_row{};
    for (int block = 0; block < 4; ++block) {
        const float current_scale = kI8ActivationScale[block];
        for (int t = frames - 1; t >= 0; --t) {
            for (int channel = 0; channel < kChannels; ++channel) {
                int32_t accumulator = 0;
                for (int kernel = 0; kernel < 5; ++kernel) {
                    const int source_t = t - (4 - kernel) * dilations[block];
                    if (source_t < 0) continue;
                    accumulator += static_cast<int32_t>(
                        ws.current[static_cast<size_t>(source_t) * kChannels + channel]) *
                        static_cast<int32_t>(dw_weight[block][channel * 5 + kernel]);
                }
                const float value = silu_lut(
                    accumulator * (current_scale * dw_scale[block][channel]) +
                    dw_bias[block][channel]);
                depthwise_row[channel] =
                    quantize(value, kI8DepthwiseScale[block], saturated);
            }
            cooperative_verification_yield();
            const int8_t* source = depthwise_row.data();
            for (int out = 0; out < kChannels; ++out) {
                int32_t accumulator = 0;
                const int8_t* weight = pw_weight[block] + out * kChannels;
                for (int in = 0; in < kChannels; ++in) {
                    accumulator += static_cast<int32_t>(source[in]) *
                                   static_cast<int32_t>(weight[in]);
                }
                const float residual =
                    ws.current[static_cast<size_t>(t) * kChannels + out] * current_scale;
                // Preserve the reference's rounded pointwise-plus-bias value
                // before adding the residual. Arena aliasing must not change
                // this into weighted + (bias + residual) under fast-math.
                const volatile float pointwise_with_bias =
                    accumulator * (kI8DepthwiseScale[block] * pw_scale[block][out]) +
                    pw_bias[block][out];
                const float value = silu_lut(pointwise_with_bias + residual);
                ws.current.set(static_cast<size_t>(t) * kChannels + out,
                    quantize(value, kI8ActivationScale[block + 1], saturated));
            }
            cooperative_verification_yield();
        }
    }
    return true;
}

void compute_base_logits(int frame, std::array<float, kBaseClasses>& logits) {
    const Workspace& ws = workspace();
    const auto hidden = ws.current.data() + frame * kChannels;
    const float hidden_scale = kI8ActivationScale[4];
    for (int out = 0; out < kBaseClasses; ++out) {
        int32_t accumulator = 0;
        const int8_t* weight = kI8HeadWeight + out * kChannels;
        for (int channel = 0; channel < kChannels; ++channel) {
            accumulator += static_cast<int32_t>(hidden[channel]) *
                           static_cast<int32_t>(weight[channel]);
        }
        logits[out] = accumulator * (hidden_scale * kI8HeadScale[out]) +
                      kI8HeadBias[out];
    }
}

float log_add(float a, float b) {
    if (a < b) std::swap(a, b);
    if (a <= kNegativeInfinity * 0.5f) return a;
    return a + std::log1p(std::exp(b - a));
}

struct TemporalEvidence {
    float ctc = 0.0f;
    bool cascade = false;
    std::array<float, 5> margins{};
    std::array<float, 5> counts{};
    int wake_end_frame = -1;
};

TemporalEvidence temporal_evidence(int frames) {
    TemporalEvidence result{};
    constexpr int extended[kBaseStates] = {0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0};
    std::array<float, kBaseStates> dp{};
    std::array<float, kBaseStates> next{};
    Workspace& ws = workspace();
    float* const cache = ws.heads;
    unsigned char* const choices = reinterpret_cast<unsigned char*>(cache +
        static_cast<size_t>(frames) * kBaseClasses);
    const size_t choice_bytes = (static_cast<size_t>(frames) * kBaseStates + 3) / 4;
    std::memset(choices, 0, choice_bytes);
    for (int t = 0; t < frames; ++t) {
        std::array<float, kBaseClasses> row{};
        compute_base_logits(t, row);
        std::memcpy(cache + t * kBaseClasses, row.data(), sizeof(row));
    }
    auto set_choice = [&](size_t index, uint8_t step) {
        const unsigned shift = static_cast<unsigned>((index & 3u) * 2u);
        choices[index >> 2u] = static_cast<uint8_t>(
            (choices[index >> 2u] & ~(3u << shift)) | (step << shift));
    };
    auto get_choice = [&](size_t index) -> uint8_t {
        const unsigned shift = static_cast<unsigned>((index & 3u) * 2u);
        return static_cast<uint8_t>((choices[index >> 2u] >> shift) & 3u);
    };
    std::array<float, kBaseClasses> logits0{};
    std::memcpy(logits0.data(), cache, sizeof(logits0));

    dp.fill(kNegativeInfinity);
    dp[0] = logits0[0];
    dp[1] = logits0[1];
    float blank_sum = logits0[0];
    for (int t = 1; t < frames; ++t) {
        std::array<float, kBaseClasses> logits{};
        std::memcpy(logits.data(), cache + t * kBaseClasses, sizeof(logits));
        blank_sum += logits[0];
        for (int state = 0; state < kBaseStates; ++state) {
            float value = dp[state];
            if (state >= 1) value = log_add(value, dp[state - 1]);
            if (state >= 2 && extended[state] != 0 &&
                extended[state] != extended[state - 2]) {
                value = log_add(value, dp[state - 2]);
            }
            next[state] = value + logits[extended[state]];
        }
        dp = next;
    }
    result.ctc = (log_add(dp[10], dp[9]) - blank_sum) / frames;

    dp.fill(kNegativeInfinity);
    dp[0] = logits0[0];
    dp[1] = logits0[1];
    for (int t = 1; t < frames; ++t) {
        std::array<float, kBaseClasses> logits{};
        std::memcpy(logits.data(), cache + t * kBaseClasses, sizeof(logits));
        for (int state = 0; state < kBaseStates; ++state) {
            float best = dp[state];
            int8_t step = 0;
            if (state >= 1 && dp[state - 1] > best) {
                best = dp[state - 1];
                step = 1;
            }
            if (state >= 2 && extended[state] != 0 &&
                extended[state] != extended[state - 2] &&
                dp[state - 2] > best) {
                best = dp[state - 2];
                step = 2;
            }
            next[state] = best + logits[extended[state]];
            set_choice(static_cast<size_t>(t) * kBaseStates + state, static_cast<uint8_t>(step));
        }
        dp = next;
    }
    int state = dp[10] >= dp[9] ? 10 : 9;
    std::array<float, 5> margin_sum{};
    for (int t = frames - 1; t >= 0; --t) {
        const int label = extended[state];
        if (label >= 1 && label <= 5) {
            if (label == 5 && result.wake_end_frame < 0) {
                result.wake_end_frame = t;
            }
            std::array<float, kBaseClasses> logits{};
        std::memcpy(logits.data(), cache + t * kBaseClasses, sizeof(logits));
#if defined(__FAST_MATH__)
            // Preserve the reference fast-math executor's observed rounded
            // (sum + label) - blank accumulation. Alias changes must not let
            // the optimizer silently choose sum + (label - blank) instead.
            const volatile float sum_plus_label = margin_sum[label - 1] + logits[label];
            margin_sum[label - 1] = sum_plus_label - logits[0];
#else
            margin_sum[label - 1] += logits[label] - logits[0];
#endif
            result.counts[label - 1] += 1.0f;
        }
        if (t > 0) {
            state = std::max(0, state - static_cast<int>(
                get_choice(static_cast<size_t>(t) * kBaseStates + state)));
        }
    }
    for (int i = 0; i < 5; ++i) {
        result.margins[i] = result.counts[i] > 0.0f
            ? margin_sum[i] / result.counts[i] : -10.0f;
    }
    const float early = 0.5f * (result.margins[0] + result.margins[1]);
    const float late = (result.margins[2] + result.margins[3] + result.margins[4]) / 3.0f;
    const float minimum_late = std::min({result.margins[2], result.margins[3], result.margins[4]});
    float total = 0.0f;
    for (float count : result.counts) total += count;
    result.cascade =
        result.margins[2] > 0.0f && result.margins[3] > 0.0f &&
        result.margins[4] > 0.0f && total >= 10.0f &&
        (late > early || minimum_late >= 0.45f) &&
        (result.counts[4] >= result.counts[3] || total >= 12.0f);
    return result;
}

float global_acoustic_score(int frames, float duration_seconds) {
    const Workspace& ws = workspace();
    const float hidden_scale = kI8ActivationScale[4];
    float score = kI8ClassifierBias;
    auto add = [&](int index, float value) {
        score += ((value - kI8ClassifierMean[index]) *
                  kI8ClassifierInverseScale[index]) *
                 kI8ClassifierWeight[index];
    };
    add(0, duration_seconds);
    for (int bin = 0; bin < kBins; ++bin) {
        int begin = bin * frames / kBins;
        int end = (bin + 1) * frames / kBins;
        if (end <= begin) end = std::min(frames, begin + 1);
        const int count = std::max(1, end - begin);
        for (int channel = 0; channel < kChannels; ++channel) {
            int32_t sum = 0;
            int maximum = -127;
            for (int t = begin; t < end; ++t) {
                const int value = ws.current[static_cast<size_t>(t) * kChannels + channel];
                sum += value;
                maximum = std::max(maximum, value);
            }
            const int base = 1 + bin * kChannels * 2;
            add(base + channel, static_cast<float>(sum) * hidden_scale / count);
            add(base + kChannels + channel, maximum * hidden_scale);
        }
    }
    return score;
}

void pclr_logits(int frame, std::array<float, kPclrClasses>& logits,
                 uint32_t& saturated) {
    const Workspace& ws = workspace();
    const float encoder_scale = kI8ActivationScale[4];

    // Standardization and activation quantization depend on the input only,
    // not on the output neuron. V6.3.0 recalculated them once per each of the
    // 96 output neurons, which preserved scores but made one ESP32 candidate
    // monopolize CPU1 long enough to starve IDLE1. Quantize each context value
    // once and reuse it for every dot product. Saturation accounting is scaled
    // to retain the previous diagnostic semantics exactly.
    std::array<int8_t, kContextTaps.size() * kChannels> quantized_context{};
    uint32_t context_saturated = 0;
    for (int slot = 0; slot < static_cast<int>(kContextTaps.size()); ++slot) {
        const int source_t = std::max(0, frame + kContextTaps[slot]);
        const auto source = ws.current.data() + source_t * kChannels;
        for (int channel = 0; channel < kChannels; ++channel) {
            const int input_index = slot * kChannels + channel;
            const float standardized =
                (source[channel] * encoder_scale - kPclrInputMean[input_index]) /
                kPclrInputScale[input_index];
            quantized_context[input_index] = quantize(
                standardized, kPclrActivationScale[0], context_saturated);
        }
    }
    saturated += context_saturated * kPclrHidden;

    // The exported layer-0 matrix is input-major. Accumulate outputs in the
    // same integer order while walking every 96-weight row sequentially. This
    // avoids the 96-byte-stride flash reads that dominated ESP32 verification.
    std::array<int32_t, kPclrHidden> layer0_accumulator{};
    for (int input = 0;
         input < static_cast<int>(quantized_context.size()); ++input) {
        const int32_t q = static_cast<int32_t>(quantized_context[input]);
        const int8_t* weight = kPclrLayer0Weight + input * kPclrHidden;
        for (int out = 0; out < kPclrHidden; ++out) {
            layer0_accumulator[out] += q * static_cast<int32_t>(weight[out]);
        }
    }
    std::array<float, kPclrHidden> hidden{};
    for (int out = 0; out < kPclrHidden; ++out) {
        hidden[out] = std::max(
            0.0f,
            layer0_accumulator[out] * (kPclrActivationScale[0] *
                                       kPclrLayer0WeightScale[out]) +
                kPclrLayer0Bias[out]);
    }

    std::array<int8_t, kPclrHidden> quantized_hidden{};
    uint32_t hidden_saturated = 0;
    for (int in = 0; in < kPclrHidden; ++in) {
        quantized_hidden[in] = quantize(
            hidden[in], kPclrActivationScale[1], hidden_saturated);
    }
    saturated += hidden_saturated * kPclrClasses;

    std::array<int32_t, kPclrClasses> layer1_accumulator{};
    for (int in = 0; in < kPclrHidden; ++in) {
        const int32_t q = static_cast<int32_t>(quantized_hidden[in]);
        const int8_t* weight = kPclrLayer1Weight + in * kPclrClasses;
        for (int out = 0; out < kPclrClasses; ++out) {
            layer1_accumulator[out] += q * static_cast<int32_t>(weight[out]);
        }
    }
    for (int out = 0; out < kPclrClasses; ++out) {
        logits[out] = layer1_accumulator[out] *
            (kPclrActivationScale[1] * kPclrLayer1WeightScale[out]) +
            kPclrLayer1Bias[out];
    }
    const float maximum = *std::max_element(logits.begin(), logits.end());
    float denominator = 0.0f;
    for (float value : logits) denominator += std::exp(value - maximum);
    const float normalizer = maximum + std::log(denominator);
    for (float& value : logits) value -= normalizer;
}

struct PhoneticPath {
    std::array<uint8_t, 8> sequence{};
    uint8_t length = 0;
    constexpr uint8_t label(int state) const {
        return (state & 1) ? sequence[static_cast<size_t>(state / 2)] : 0;
    }
};
constexpr std::array<PhoneticPath, 20> make_phonetic_paths() {
    std::array<PhoneticPath, 20> paths{};
    for (int i = 0; i < 8; ++i) paths[0].sequence[i] = static_cast<uint8_t>(i + 1);
    paths[0].length = 8;
    int cursor = 1;
    for (int removed = 1; removed <= 8; ++removed) {
        auto& p = paths[cursor++];
        for (int label = 1; label <= 8; ++label)
            if (label != removed) p.sequence[p.length++] = static_cast<uint8_t>(label);
    }
    for (int swapped = 1; swapped <= 7; ++swapped) {
        auto& p = paths[cursor++];
        for (int label = 1; label <= 8; ++label)
            p.sequence[p.length++] = static_cast<uint8_t>(
                label == swapped ? label + 1 : label == swapped + 1 ? label - 1 : label);
    }
    for (const auto range : {std::array<int,2>{2,8}, {3,8}, {1,7}, {1,6}}) {
        auto& p = paths[cursor++];
        for (int label=range[0]; label<=range[1]; ++label)
            p.sequence[p.length++] = static_cast<uint8_t>(label);
    }
    return paths;
}
constexpr auto kPhoneticPaths = make_phonetic_paths();
static_assert(sizeof(kPhoneticPaths) == 180, "Unexpected path descriptor padding");
struct CtcAccumulator {
    const PhoneticPath& path;
    float* dp;
    int states() const { return 2 * path.length + 1; }
    void initialize(const std::array<float, kPclrClasses>& logits) {
        std::fill(dp, dp + 17, kNegativeInfinity);
        dp[0] = logits[0];
        if (states() > 1) dp[1] = logits[path.label(1)];
    }
    void update(const std::array<float, kPclrClasses>& logits) {
        // Descending state order preserves every previous-frame dependency.
        for (int state = states() - 1; state >= 0; --state) {
            const uint8_t current_label = path.label(state);
            float value = dp[state];
            if (state >= 1) value = log_add(value, dp[state - 1]);
            if (state >= 2 && current_label != 0 &&
                current_label != path.label(state - 2)) {
                value = log_add(value, dp[state - 2]);
            }
            dp[state] = value + logits[current_label];
        }
    }
    float finish(float blank_sum, int frames) const {
        float value = dp[states() - 1];
        if (states() > 1) value = log_add(value, dp[states() - 2]);
        return (value - blank_sum) / frames;
    }
};

std::array<float, kPclrEvidence> phonetic_evidence(
    int frames, uint32_t& saturated) {
    // Temporal traceback and logits are dead now. Reuse the same float
    // head region for the 20 x 17 CTC recurrence values (1,360 bytes).
    float* const recurrence = workspace().heads;
    std::array<float, 8> peaks{};
    peaks.fill(kNegativeInfinity);
    std::array<int, 8> peak_order{};
    std::array<int, 8> occupancy{};
    std::array<float, kPclrClasses> logits{};
    float blank_sum = 0.0f;
    for (int frame = 0; frame < frames; ++frame) {
        pclr_logits(frame, logits, saturated);
        blank_sum += logits[0];
        if (frame == 0) {
            for (size_t p=0; p<kPhoneticPaths.size(); ++p)
                CtcAccumulator{kPhoneticPaths[p], recurrence + p*17}.initialize(logits);
        } else {
            for (size_t p=0; p<kPhoneticPaths.size(); ++p)
                CtcAccumulator{kPhoneticPaths[p], recurrence + p*17}.update(logits);
        }
        const int winner = static_cast<int>(
            std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
        if (winner >= 1) ++occupancy[winner - 1];
        for (int state = 0; state < 8; ++state) {
            const float margin = logits[state + 1] - logits[0];
            if (margin > peaks[state]) {
                peaks[state] = margin;
                peak_order[state] = frame;
            }
        }
        cooperative_verification_yield();
    }

    std::array<float, 20> scores{};
    for (int i = 0; i < 20; ++i) scores[i] = CtcAccumulator{kPhoneticPaths[i], recurrence + i*17}.finish(blank_sum, frames);
    const float target = scores[0];
    const float max_deletion = *std::max_element(scores.begin() + 1, scores.begin() + 9);
    const float max_swap = *std::max_element(scores.begin() + 9, scores.begin() + 16);
    const float max_prefix = std::max(scores[16], scores[17]);
    const float max_suffix = std::max(scores[18], scores[19]);
    float mean_peak = 0.0f;
    float min_peak = peaks[0];
    int ordered = 0;
    int occupied = 0;
    for (int i = 0; i < 8; ++i) {
        mean_peak += peaks[i];
        min_peak = std::min(min_peak, peaks[i]);
        occupied += occupancy[i] > 0 ? 1 : 0;
        if (i < 7 && peak_order[i + 1] > peak_order[i]) ++ordered;
    }
    std::array<float, kPclrEvidence> evidence{};
    evidence[0] = target;
    evidence[1] = target - max_deletion;
    evidence[2] = target - max_swap;
    evidence[3] = target - max_prefix;
    evidence[4] = target - max_suffix;
    evidence[5] = mean_peak / 8.0f;
    evidence[6] = min_peak;
    evidence[7] = static_cast<float>(ordered) / 7.0f;
    evidence[8] = static_cast<float>(occupied);
    for (int i = 0; i < 8; ++i) {
        evidence[9 + i] = peaks[i];
        evidence[17 + i] = static_cast<float>(occupancy[i]) / frames;
    }
    return evidence;
}

float calibrated(const float* values, int count, const float* mean,
                 const float* scale, const float* weight, float bias) {
    float score = bias;
    for (int i = 0; i < count; ++i) {
        score += ((values[i] - mean[i]) / scale[i]) * weight[i];
    }
    return std::clamp(score, -6.0f, 6.0f);
}

float calibrated_phonetic(const std::array<float, kPclrEvidence>& evidence) {
    return calibrated(evidence.data(), kPclrEvidence, kPhoneticMean,
                      kPhoneticScale, kPhoneticWeight, kPhoneticBias[0]);
}

}  // namespace

size_t original_candidate_arena_floats(int frames) noexcept {
    if (frames < 6 || frames > 320) return 0;
    const size_t f = static_cast<size_t>(frames);
    const size_t hidden_floats = f * kChannels / sizeof(float);
    const size_t temporal_floats = f * kBaseClasses + (f * kBaseStates + 15) / 16;
    const size_t head_floats = std::max(temporal_floats, size_t{20 * 17});
    return std::max(f * kMelBands, hidden_floats + head_floats);
}
void initialize_int8_candidate_runtime(int maximum_frames) {
    // Initialization reserves no second tensor: the StreamingCore owns and
    // reserves the aligned float arena before microphone capture starts.
    workspace().maximum_frames = maximum_frames >= 6 && maximum_frames <= 320
        ? maximum_frames : 0;
}
Int8CandidateResult evaluate_original_candidate_consuming(
    float* features, size_t storage_floats, int frames, float duration_seconds) {
    Int8CandidateResult result{};
    Workspace& ws = workspace();
    const size_t required = original_candidate_arena_floats(frames);
    if (!features || !required || storage_floats < required ||
        frames > ws.maximum_frames || duration_seconds <= 0.0f || ws.active) return result;
    ws.active = true;
    struct ActiveGuard { bool& active; ~ActiveGuard() { active = false; } } guard{ws.active};
    ws.heads = features + static_cast<size_t>(frames) * kChannels / sizeof(float);
    if (!encode(features, frames, result.saturated_values)) return result;

    const float acoustic = global_acoustic_score(frames, duration_seconds);
    const TemporalEvidence temporal = temporal_evidence(frames);
    const auto phonetic = phonetic_evidence(frames, result.saturated_values);
    const float global_values[3] = {
        acoustic, duration_seconds, static_cast<float>(frames)};
    float temporal_values[14] = {
        temporal.ctc,
        temporal.cascade ? 1.0f : 0.0f,
        duration_seconds,
        static_cast<float>(frames),
    };
    for (int i = 0; i < 5; ++i) {
        temporal_values[4 + i] = temporal.margins[i];
        temporal_values[9 + i] = temporal.counts[i];
    }
    result.global_score = calibrated(
        global_values, 3, kGlobalMean, kGlobalScale, kGlobalWeight, kGlobalBias[0]);
    result.temporal_score = calibrated(
        temporal_values, 14, kTemporalMean, kTemporalScale,
        kTemporalWeight, kTemporalBias[0]);
    result.phonetic_score = calibrated_phonetic(phonetic);
    result.joint_score =
        kJointGlobalWeight * result.global_score +
        kJointTemporalWeight * result.temporal_score +
        kJointPhoneticWeight * result.phonetic_score;
    result.original_wake = result.joint_score >= kJointThreshold;
    result.wake = result.original_wake;
    result.score = result.joint_score;
    result.margin = result.joint_score - kJointThreshold;
    result.frames = frames;
    result.wake_end_frame = temporal.wake_end_frame;
    result.state_margins = temporal.margins;
    result.state_counts = temporal.counts;
    result.valid = true;
    return result;
}

#if !defined(ESP_PLATFORM)
// Non-destructive compatibility API for host differential tests only. The live
// firmware must use evaluate_original_candidate_consuming and its sole arena.
Int8CandidateResult evaluate_original_candidate(
    const float* features, int frames, float duration_seconds) {
    const size_t required = original_candidate_arena_floats(frames);
    if (!features || !required || frames > workspace().maximum_frames) return {};
    auto& arena = workspace().legacy_arena;
    arena.resize(required);
    std::copy(features, features + static_cast<size_t>(frames)*kMelBands, arena.begin());
    return evaluate_original_candidate_consuming(arena.data(), arena.size(), frames, duration_seconds);
}
#endif
} // namespace crescendo
