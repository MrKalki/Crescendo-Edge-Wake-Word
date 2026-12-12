#include "streaming_core.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <cstdlib>
#include <vector>

#ifdef ESP_PLATFORM
#include "esp_timer.h"
#include "esp_heap_caps.h"
#endif

#include "crescendo_frontend.h"
#include "int8_candidate_model.h"
#include "resource_budget.h"
#include "wake_window_selector.h"
#include "noise_relative_endpoint.h"

namespace crescendo {
namespace {

enum class Lifecycle : uint8_t {
    Calibrating,
    Armed,
    WakeCapturing,
    Verifying,
    CommandAwaitSpeech,
    CommandRecording,
    WaitFreshSilence,
};

constexpr int kCalibrationBlocks = 100;          // 5.00 s at 50 ms/block
constexpr int kCalibrationProgressBlocks = 20;   // one visible update/second
constexpr int kVadPreRollSamples = 4000;          // 250 ms
// A 50 ms speech-band marker starts a provisional capture; a second marker
// within 200 ms confirms it. Anchor both the pre-roll and 1.50 s bound to the
// first marker so earlier noise cannot consume the word's capture allowance.
constexpr int kSpeechConfirmBlocks = 4;           // 200 ms after first marker
constexpr float kSpeechHighpassRms = 0.010f;
constexpr float kSpeechHighpassFraction = 0.30f;
// 2nd-order Butterworth high-pass at 300 Hz / 16 kHz. Eligibility only:
// exact PCM stored for the frozen frontend and verifier is never filtered.
constexpr float kSpeechB0 = 0.92006616f;
constexpr float kSpeechB1 = -1.84013232f;
constexpr float kSpeechB2 = 0.92006616f;
constexpr float kSpeechA1 = -1.83373266f;
constexpr float kSpeechA2 = 0.84653197f;
constexpr int kVadMinCandidateSamples = 13600;    // 850 ms: enough for either model window
constexpr int kVadTrailingSilenceSamples = 4000;  // 250 ms
// The endpoint detector confirms 250 ms of band-relative quiet. The
// frozen model takes its normal selected view; untouched PCM remains in the
// ring for the wake/command handoff.
constexpr int kModelTrailingContextSamples = 2400;  // 150 ms
// Hard acoustic capture bound. Verification never runs before sealing.
constexpr int kVadMaximumCaptureSamples = resource_budget::kMaximumCandidateSamples; // 1.50 s
constexpr int kFreshSilenceSamples = 4000;        // 250 ms
constexpr int kCommandFeedbackDecisionSamples = 4000;  // 250 ms
constexpr int kCommandStartBlocks = 2;             // 100 ms sustained activity
constexpr int kCommandBoundaryGuardSamples = 2400; // 150 ms; detection only
constexpr uint64_t kCommandWaitTimeoutUs = 3000000; // 3.00 s after listen cue
constexpr float kVadStartFloor = 0.0025f;
// Background calibration and the foreground estimate remain available for
// endpointing/telemetry. A speech-band marker now opens wake candidates.
constexpr float kFixedForegroundStartRms = 0.0040f;
constexpr float kNoiseTrackingForegroundQuietRms = 0.0020f;
// Ambient upward adaptation is deliberately capped. A spoken word cannot
// teach itself into the noise floor, while a persistent room/fan change can
// still be learned over tens of seconds.
constexpr float kNoiseFloorMaxRisePerBlock = 0.000025f;
constexpr float kMaximumSaneThreshold = 0.50f;
// Eligibility only: remove sub-speech DC/very-low-frequency wander without
// modifying a single PCM sample presented to the frozen fusion frontend.
constexpr float kEligibilityDcBlockPole = 0.98f;
// Sealed candidate selection lives in wake_window_selector.h. It reuses the
// existing exact-PCM ring/spill and hands one contiguous view to the frozen
// frontend and joint verifier; no new candidate audio buffer is allocated.

uint64_t stage_clock_us() {
#ifdef ESP_PLATFORM
    return static_cast<uint64_t>(esp_timer_get_time());
#else
    return 0;
#endif
}

uint32_t stage_elapsed_us(uint64_t started) {
#ifdef ESP_PLATFORM
    return static_cast<uint32_t>(stage_clock_us() - started);
#else
    (void)started;
    return 0;
#endif
}

struct Candidate {
    uint32_t id = 0;
    uint64_t start = 0;
    uint64_t trigger = 0;
    uint64_t end = 0;
    uint64_t model_start = 0;
    uint64_t model_end = 0;
    int trailing_silence = 0;
    float silence_threshold = kSilenceFloor;
    const char* end_reason = "unset";
};

}  // namespace

struct StreamingCore::Impl {
    struct RingSlice {
        const Impl* core;
        int first_index;
        int samples;
    };
    // Keep only a short rolling pre-roll ring. The full candidate exists only
    // while that candidate is alive; it is released at its last PCM read.
    std::vector<int16_t> ring = std::vector<int16_t>(kRingSamples, 0);
    // FULL/PHASE-B candidate ownership: the newest 300 ms remains in the
    // existing rolling ring. Samples that would age out are stored losslessly
    // in Rice-coded 50 ms blocks. The reader reconstructs the exact PCM16 bits,
    // so the frozen frontend/model sees byte-identical input.
    struct LosslessSpillStore {
        static constexpr int kBlockSamples = kAudioBlockSamples;
        static constexpr int kMaxBlocks =
            (kVadMaximumCaptureSamples - kRingSamples + kBlockSamples - 1) /
            kBlockSamples;
        struct Block {
            uint8_t* data = nullptr;
            uint16_t bytes = 0;
            uint16_t samples = 0;
            uint8_t rice_k = 0;
            uint8_t order = 0;  // 0=raw PCM16, 2=second-order Rice residuals
        };
        std::array<Block, kMaxBlocks> blocks{};
        int block_count = 0;
        int total_samples = 0;
        mutable int cached_block = -1;
        mutable int16_t* decoded = nullptr;

        static void* alloc_bytes(size_t bytes) {
#ifdef ESP_PLATFORM
            void* p = heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
            if (!p) p = heap_caps_malloc(bytes, MALLOC_CAP_8BIT);
            return p;
#else
            return std::malloc(bytes);
#endif
        }
        static void free_bytes(void* p) {
#ifdef ESP_PLATFORM
            heap_caps_free(p);
#else
            std::free(p);
#endif
        }
        static uint32_t zigzag(int32_t v) {
            const int64_t x = v;
            return x < 0 ? static_cast<uint32_t>((-x * 2) - 1)
                         : static_cast<uint32_t>(x * 2);
        }
        static int32_t unzigzag(uint32_t z) {
            return (z & 1u) ? -static_cast<int32_t>((z + 1u) >> 1)
                            : static_cast<int32_t>(z >> 1);
        }
        void clear() {
            for (int i = 0; i < block_count; ++i) {
                if (blocks[static_cast<size_t>(i)].data) {
                    free_bytes(blocks[static_cast<size_t>(i)].data);
                }
                blocks[static_cast<size_t>(i)] = Block{};
            }
            if (decoded) { free_bytes(decoded); decoded = nullptr; }
            block_count = 0;
            total_samples = 0;
            cached_block = -1;
        }
        ~LosslessSpillStore() { clear(); }

        template <typename Getter>
        bool append_block(Getter get, int count) {
            if (count <= 0 || count > kBlockSamples || block_count >= kMaxBlocks) return false;
            Block out{};
            out.samples = static_cast<uint16_t>(count);
            if (count < 3) {
                out.order = 0;
                out.bytes = static_cast<uint16_t>(count * sizeof(int16_t));
                out.data = static_cast<uint8_t*>(alloc_bytes(out.bytes));
                if (!out.data) return false;
                for (int i=0;i<count;++i) {
                    const uint16_t u = static_cast<uint16_t>(get(i));
                    out.data[2*i] = static_cast<uint8_t>(u & 0xffu);
                    out.data[2*i+1] = static_cast<uint8_t>(u >> 8);
                }
            } else {
                uint64_t best_bits = UINT64_MAX;
                int best_k = 0;
                for (int k=0;k<=15;++k) {
                    uint64_t bits = 0;
                    int32_t a = get(0), b = get(1);
                    for (int i=2;i<count;++i) {
                        const int32_t c = get(i);
                        const uint32_t z = zigzag(c - 2*b + a);
                        bits += static_cast<uint64_t>(z >> k) + 1u + static_cast<uint64_t>(k);
                        a=b; b=c;
                    }
                    if (bits < best_bits) { best_bits=bits; best_k=k; }
                }
                const size_t rice_bytes = 4u + static_cast<size_t>((best_bits + 7u) / 8u);
                const size_t raw_bytes = static_cast<size_t>(count) * sizeof(int16_t);
                if (rice_bytes >= raw_bytes) {
                    out.order = 0;
                    out.bytes = static_cast<uint16_t>(raw_bytes);
                    out.data = static_cast<uint8_t*>(alloc_bytes(raw_bytes));
                    if (!out.data) return false;
                    for (int i=0;i<count;++i) {
                        const uint16_t u = static_cast<uint16_t>(get(i));
                        out.data[2*i] = static_cast<uint8_t>(u & 0xffu);
                        out.data[2*i+1] = static_cast<uint8_t>(u >> 8);
                    }
                } else {
                    out.order = 2;
                    out.rice_k = static_cast<uint8_t>(best_k);
                    out.bytes = static_cast<uint16_t>(rice_bytes);
                    out.data = static_cast<uint8_t*>(alloc_bytes(rice_bytes));
                    if (!out.data) return false;
                    const uint16_t u0 = static_cast<uint16_t>(get(0));
                    const uint16_t u1 = static_cast<uint16_t>(get(1));
                    out.data[0]=static_cast<uint8_t>(u0); out.data[1]=static_cast<uint8_t>(u0>>8);
                    out.data[2]=static_cast<uint8_t>(u1); out.data[3]=static_cast<uint8_t>(u1>>8);
                    size_t byte_pos=4; uint8_t bit_pos=0;
                    if (byte_pos < rice_bytes) out.data[byte_pos]=0;
                    auto put_bit = [&](uint32_t bit) {
                        if (bit) out.data[byte_pos] |= static_cast<uint8_t>(1u << bit_pos);
                        ++bit_pos;
                        if (bit_pos == 8) {
                            bit_pos=0; ++byte_pos;
                            if (byte_pos < rice_bytes) out.data[byte_pos]=0;
                        }
                    };
                    int32_t a=get(0), b=get(1);
                    for (int i=2;i<count;++i) {
                        const int32_t c=get(i);
                        const uint32_t z=zigzag(c - 2*b + a);
                        const uint32_t q=z >> best_k;
                        for (uint32_t j=0;j<q;++j) put_bit(1);
                        put_bit(0);
                        for (int j=0;j<best_k;++j) put_bit((z >> j) & 1u);
                        a=b; b=c;
                    }
                }
            }
            blocks[static_cast<size_t>(block_count++)]=out;
            total_samples += count;
            cached_block=-1;
            return true;
        }

        bool decode_block(int b) const {
            if (b < 0 || b >= block_count) return false;
            const Block& in=blocks[static_cast<size_t>(b)];
            const int count=in.samples;
            if (!in.data || count <= 0) return false;
            if (!decoded) {
                decoded = static_cast<int16_t*>(alloc_bytes(kBlockSamples * sizeof(int16_t)));
                if (!decoded) return false;
            }
            if (in.order == 0) {
                for (int i=0;i<count;++i) {
                    const uint16_t u = static_cast<uint16_t>(in.data[2*i]) |
                        (static_cast<uint16_t>(in.data[2*i+1]) << 8);
                    decoded[i] = static_cast<int16_t>(u);
                }
            } else {
                const uint16_t u0=static_cast<uint16_t>(in.data[0]) |
                    (static_cast<uint16_t>(in.data[1])<<8);
                const uint16_t u1=static_cast<uint16_t>(in.data[2]) |
                    (static_cast<uint16_t>(in.data[3])<<8);
                decoded[0]=static_cast<int16_t>(u0); decoded[1]=static_cast<int16_t>(u1);
                size_t byte_pos=4; uint8_t bit_pos=0;
                auto get_bit = [&]() -> uint32_t {
                    if (byte_pos >= in.bytes) return 0;
                    const uint32_t bit=(in.data[byte_pos] >> bit_pos) & 1u;
                    ++bit_pos; if (bit_pos==8) { bit_pos=0; ++byte_pos; }
                    return bit;
                };
                for (int i=2;i<count;++i) {
                    uint32_t q=0; while (get_bit()) ++q;
                    uint32_t r=0; for (int j=0;j<in.rice_k;++j) r |= get_bit() << j;
                    const uint32_t z=(q << in.rice_k) | r;
                    const int32_t pred=2*static_cast<int32_t>(decoded[i-1]) -
                        static_cast<int32_t>(decoded[i-2]);
                    decoded[i] = static_cast<int16_t>(pred + unzigzag(z));
                }
            }
            cached_block=b;
            return true;
        }
        int16_t get(int index) const {
            if (index < 0 || index >= total_samples) return 0;
            const int b=index / kBlockSamples;
            if (b != cached_block && !decode_block(b)) return 0;
            return decoded[index - b*kBlockSamples];
        }
        void release_complete_blocks_before(int sample_offset) {
            if (sample_offset <= 0 || block_count <= 0) return;
            const int complete = std::min(block_count, sample_offset / kBlockSamples);
            for (int i = 0; i < complete; ++i) {
                Block& block = blocks[static_cast<size_t>(i)];
                if (block.data) {
                    free_bytes(block.data);
                    block.data = nullptr;
                    block.bytes = 0;
                }
                if (cached_block == i) cached_block = -1;
            }
            // Once the full spill prefix is retired, the 50 ms decode cache is
            // also dead. Free it before the model arena starts growing.
            if (complete == block_count && decoded) {
                free_bytes(decoded);
                decoded = nullptr;
                cached_block = -1;
            }
        }
        size_t allocated_bytes() const {
            size_t n=0; for (int i=0;i<block_count;++i) n += blocks[static_cast<size_t>(i)].bytes;
            return n;
        }
    };
    LosslessSpillStore candidate_spill;
    uint64_t candidate_store_start = 0;
    bool candidate_store_active = false;
    std::array<int16_t, kAudioBlockSamples> pending{};
    size_t pending_count = 0;
    int ring_write = 0;
    uint64_t ring_total = 0;

    EventCallback callback = nullptr;
    void* callback_user = nullptr;
    CommandSink sink{};
    CandidateSink candidate_sink{};
    CoreStats counters{};
    Lifecycle lifecycle = Lifecycle::Calibrating;
    Candidate candidate{};
    uint32_t utterance_count = 0;

    float noise_floor = 0.0005f;
    float noise_deviation = 0.0001f;
    // Raw thresholds remain for diagnostics and command endpointing. Wake
    // start keeps its speech marker; wake end uses noise_endpoint.
    float calibrated_start_threshold = kVadStartFloor;
    float calibrated_release_threshold = kSilenceFloor;
    std::array<float, kCalibrationBlocks> calibration_rms{};
    int calibration_blocks = 0;
    int activity_blocks = 0;
    bool candidate_provisional = false;
    int candidate_confirmation_blocks = 0;
    float candidate_first_foreground = 0.0f;
    NoiseRelativeEndpoint noise_endpoint{};
    int fresh_silence_samples = 0;
    uint64_t command_armed_sample = 0;
    uint64_t command_wait_started_sample = 0;
    uint64_t command_wait_started_us = 0;
    uint64_t aligned_wake_end_sample = 0;
    uint64_t command_start_sample = 0;
    uint32_t command_samples = 0;
    uint32_t command_trailing = 0;
    int command_activity_blocks = 0;
    uint64_t command_first_active_sample = 0;
    bool command_sink_open = false;
    bool command_feedback_emitted = false;
    bool command_speech_seen = false;
    bool candidate_sink_open = false;
    bool eligibility_filter_ready = false;
    float eligibility_previous_input = 0.0f;
    float eligibility_previous_output = 0.0f;
    float speech_x1 = 0.0f;
    float speech_x2 = 0.0f;
    float speech_y1 = 0.0f;
    float speech_y2 = 0.0f;
    std::vector<float> feature_scratch;

    void emit(CoreEvent event) {
        if (callback) callback(callback_user, event);
    }

    size_t candidate_spilled_samples() const {
        return static_cast<size_t>(candidate_spill.total_samples);
    }

    void release_candidate_storage() {
        candidate_spill.clear();
        candidate_store_start = 0;
        candidate_store_active = false;
    }

    void preserve_candidate_evictions_before_append() {
        if (lifecycle != Lifecycle::WakeCapturing || !candidate_store_active ||
            ring_total < static_cast<uint64_t>(kRingSamples)) return;
        const uint64_t expected = candidate_store_start + candidate_spilled_samples();
        const uint64_t oldest = ring_total - kRingSamples;
        if (expected != oldest) return;  // invariant failure is caught by slice validation
        candidate_spill.append_block(
            [&](int i) { return ring_sample(static_cast<int64_t>(oldest + i)); },
            kAudioBlockSamples);
    }

    void append_block(const int16_t* pcm) {
        preserve_candidate_evictions_before_append();
        const int first = std::min(kAudioBlockSamples, kRingSamples - ring_write);
        std::copy(pcm, pcm + first, ring.begin() + ring_write);
        if (first < kAudioBlockSamples) {
            std::copy(pcm + first, pcm + kAudioBlockSamples, ring.begin());
        }
        ring_write = (ring_write + kAudioBlockSamples) % kRingSamples;
        ring_total += kAudioBlockSamples;
        counters.samples_seen = ring_total;
    }

    bool slice_pcm16(int64_t start, int64_t end, std::vector<int16_t>& out) const {
        if (end <= start) return false;
        const int64_t available_start = ring_total > kRingSamples
            ? static_cast<int64_t>(ring_total - kRingSamples) : 0;
        start = std::max(start, available_start);
        end = std::min(end, static_cast<int64_t>(ring_total));
        if (end <= start) return false;
        out.resize(static_cast<size_t>(end - start));
        for (int64_t absolute = start; absolute < end; ++absolute) {
            int index = ring_write - static_cast<int>(ring_total - absolute);
            if (index < 0) index += kRingSamples;
            else if (index >= kRingSamples) index -= kRingSamples;
            out[static_cast<size_t>(absolute - start)] = ring[index];
        }
        return true;
    }

    int16_t ring_sample(int64_t absolute) const {
        const int64_t available_start = ring_total > kRingSamples
            ? static_cast<int64_t>(ring_total - kRingSamples) : 0;
        if (absolute < available_start || absolute >= static_cast<int64_t>(ring_total)) {
            return 0;
        }
        int index = ring_write - static_cast<int>(ring_total - absolute);
        if (index < 0) index += kRingSamples;
        else if (index >= kRingSamples) index -= kRingSamples;
        return ring[static_cast<size_t>(index)];
    }

    static int16_t read_ring_slice(const void* opaque, int index) {
        const auto& slice = *static_cast<const RingSlice*>(opaque);
        if (index < 0 || index >= slice.samples) return 0;
        const size_t offset = static_cast<size_t>(slice.first_index + index);
        const size_t spilled = slice.core->candidate_spilled_samples();
        if (offset < spilled) return slice.core->candidate_spill.get(static_cast<int>(offset));
        return slice.core->ring_sample(static_cast<int64_t>(
            slice.core->candidate_store_start + offset));
    }

    struct RetireContext {
        Impl* core = nullptr;
        int first_index = 0;
    };

    static void retire_ring_slice_prefix(void* opaque, int retire_before_sample) {
        auto& ctx = *static_cast<RetireContext*>(opaque);
        if (!ctx.core || retire_before_sample <= 0) return;
        ctx.core->candidate_spill.release_complete_blocks_before(
            ctx.first_index + retire_before_sample);
    }

    RingSlice make_ring_slice(int64_t absolute_start, int samples) const {
        if (samples < 0 || !candidate_store_active ||
            absolute_start < static_cast<int64_t>(candidate_store_start)) {
            return RingSlice{this, 0, 0};
        }
        const uint64_t offset64 = static_cast<uint64_t>(absolute_start) -
            candidate_store_start;
        const uint64_t end64 = offset64 + static_cast<uint64_t>(samples);
        const uint64_t live_samples = ring_total >= candidate_store_start
            ? ring_total - candidate_store_start : 0;
        if (end64 > live_samples) return RingSlice{this, 0, 0};
        const uint64_t first_unspilled =
            candidate_store_start + candidate_spilled_samples();
        const uint64_t ring_available_start = ring_total > kRingSamples
            ? ring_total - kRingSamples : 0;
        if (first_unspilled < ring_available_start) return RingSlice{this, 0, 0};
        return RingSlice{this, static_cast<int>(offset64), samples};
    }

    static uint32_t hash_ring_slice(const RingSlice& source) {
        // FNV-1a over the exact little-endian PCM16 byte sequence. This runs
        // only when diagnostic candidate persistence is enabled.
        uint32_t hash = 2166136261u;
        for (int i = 0; i < source.samples; ++i) {
            const uint16_t value = static_cast<uint16_t>(
                read_ring_slice(&source, i));
            hash ^= static_cast<uint8_t>(value & 0xffu);
            hash *= 16777619u;
            hash ^= static_cast<uint8_t>(value >> 8);
            hash *= 16777619u;
        }
        return hash;
    }

    float block_rms(const int16_t* pcm) {
        // A stateful first-order DC blocker removes drift that changes inside
        // a 50 ms block (which one-mean-per-block subtraction cannot remove).
        // The ring still contains the untouched PCM used by joint fusion.
        double sum_squares = 0.0;
        for (int i = 0; i < kAudioBlockSamples; ++i) {
            const float input = pcm[i] * (1.0f / 32768.0f);
            if (!eligibility_filter_ready) {
                eligibility_previous_input = input;
                eligibility_previous_output = 0.0f;
                eligibility_filter_ready = true;
            }
            const float output = input - eligibility_previous_input +
                kEligibilityDcBlockPole * eligibility_previous_output;
            eligibility_previous_input = input;
            eligibility_previous_output = output;
            sum_squares += static_cast<double>(output) * output;
        }
        return static_cast<float>(std::sqrt(
            sum_squares / kAudioBlockSamples + 1.0e-12));
    }

    // Wake eligibility is evaluated in a background-compensated foreground
    // domain. The foreground gates are frozen after the initial healthy
    // calibration; later background tracking can update the noise estimate but
    // cannot make the user speak louder simply because the room got noisier.
    float foreground_rms(float observed_rms) const {
        const float observed_power = observed_rms * observed_rms;
        const float background_power = noise_floor * noise_floor;
        return std::sqrt(std::max(0.0f, observed_power - background_power));
    }

    float activity_threshold() const {
        return kFixedForegroundStartRms;
    }

    float release_threshold() const {
        // END-OF-WORD is a different problem from START-OF-WORD. The start
        // gate is fixed in foreground space so ambient noise never makes the
        // user speak louder. Silence, however, is defined relative to the
        // room. Snapshot this raw-RMS threshold when a candidate begins.
        return calibrated_release_threshold;
    }

    float command_threshold() const {
        // Command endpointing remains in raw-RMS space. This patch changes
        // wake eligibility only.
        return std::clamp(
            std::max(kRmsGate,
                     noise_floor + std::max(2.5f * noise_deviation,
                                            noise_floor * 0.35f)),
            kSilenceFloor, kMaximumSaneThreshold);
    }

    float command_start_threshold() const {
        // Avoid mixing the foreground-domain wake gate with a raw-RMS command
        // endpoint threshold. Keep only the historical fixed raw floor here.
        return std::max(command_threshold(), kVadStartFloor);
    }

    void refresh_thresholds() {
        // These raw-RMS values are retained only for command endpointing and
        // diagnostics. They no longer define the wake voice threshold.
        calibrated_start_threshold = std::clamp(
            std::max(kVadStartFloor,
                     noise_floor + std::max(4.0f * noise_deviation,
                                            noise_floor * 0.50f)),
            kVadStartFloor, kMaximumSaneThreshold);
        calibrated_release_threshold = std::clamp(
            noise_floor + std::max(2.0f * noise_deviation,
                                   noise_floor * 0.20f),
            kSilenceFloor, calibrated_start_threshold);
    }

    void update_noise(float value) {
        // Background adaptation helps normalization but can never move the
        // fixed wake gate. Track genuine background normally. If foreground-
        // like energy is present, permit only a tiny upward step so a spoken
        // word cannot teach itself into the noise floor.
        const float fg = foreground_rms(value);
        const float old_floor = noise_floor;
        // A background-like block is allowed to update normally even in a
        // noisy room. Foreground-like blocks can only move the floor upward
        // by a tiny amount, preventing speech from teaching itself into noise.
        const bool background_like = value <= calibrated_release_threshold ||
            fg <= kNoiseTrackingForegroundQuietRms;
        if (background_like) {
            noise_floor = std::clamp(0.995f * noise_floor + 0.005f * value,
                                     0.0001f, kMaximumSaneThreshold);
        } else if (value > noise_floor) {
            noise_floor = std::clamp(
                noise_floor + std::min(value - noise_floor,
                                       kNoiseFloorMaxRisePerBlock),
                0.0001f, kMaximumSaneThreshold);
        }
        const float error = std::fabs(value - old_floor);
        const float alpha = background_like ? 0.005f : 0.0005f;
        noise_deviation = std::clamp(
            (1.0f - alpha) * noise_deviation + alpha * error,
            0.00005f, kMaximumSaneThreshold);
        refresh_thresholds();
    }

    void process_calibration_block(float value) {
        calibration_rms[static_cast<size_t>(calibration_blocks++)] = value;
        if (calibration_blocks < kCalibrationBlocks) {
            if (calibration_blocks % kCalibrationProgressBlocks == 0) {
                CoreEvent progress{};
                progress.type = EventType::Calibrating;
                progress.calibration_seconds = static_cast<uint32_t>(
                    calibration_blocks * kAudioBlockSamples / kSampleRate);
                progress.message = "BACKGROUND_CALIBRATING";
                emit(progress);
            }
            return;
        }

        auto sorted = calibration_rms;
        std::sort(sorted.begin(), sorted.end());
        const float median = 0.5f * (sorted[49] + sorted[50]);
        const float p90 = sorted[89];
        std::array<float, kCalibrationBlocks> deviations{};
        for (int i = 0; i < kCalibrationBlocks; ++i) {
            deviations[static_cast<size_t>(i)] =
                std::fabs(calibration_rms[static_cast<size_t>(i)] - median);
        }
        std::sort(deviations.begin(), deviations.end());
        const float mad = 0.5f * (deviations[49] + deviations[50]);
        noise_floor = std::clamp(median, 0.0001f, kMaximumSaneThreshold);
        noise_deviation = std::clamp(
            std::max(mad, p90 - median), 0.00005f, kMaximumSaneThreshold);
        refresh_thresholds();
        calibrated_start_threshold = std::clamp(
            std::max(calibrated_start_threshold,
                     p90 + std::max(4.0f * mad, median * 0.50f)),
            kVadStartFloor, kMaximumSaneThreshold);
        calibrated_release_threshold = std::min(
            calibrated_release_threshold, calibrated_start_threshold);

        // Calibration estimates the room only. A loud room is not an unhealthy
        // microphone, so ambient RMS never causes calibration retry and never
        // changes the fixed foreground wake criterion. Input-health faults
        // (rail hits, zeros, bad DC, dead I2S) remain handled by the hardened
        // capture qualification outside this acoustic estimator.
        lifecycle = Lifecycle::Armed;
        activity_blocks = 0;

        CoreEvent complete{};
        complete.type = EventType::CalibrationComplete;
        complete.absolute_sample = ring_total;
        complete.calibration_seconds = 5;
        complete.background_rms = noise_floor;
        complete.activity_threshold = activity_threshold();
        complete.message = "BACKGROUND_CALIBRATION_COMPLETE";
        emit(complete);
    }

    void begin_candidate(float value) {
        candidate = Candidate{};
        candidate.trigger = ring_total - kAudioBlockSamples;
        candidate.start = candidate.trigger > static_cast<uint64_t>(kVadPreRollSamples)
            ? candidate.trigger - kVadPreRollSamples : 0;
        candidate.silence_threshold = release_threshold();
        lifecycle = Lifecycle::WakeCapturing;
        activity_blocks = 0;
        candidate_provisional = true;
        candidate_confirmation_blocks = 0;
        candidate_first_foreground = value;
        release_candidate_storage();
        candidate_store_start = candidate.start;
        candidate_store_active = true;
    }

    void confirm_candidate() {
        candidate_provisional = false;
        candidate.id = ++utterance_count;
        ++counters.proposals;

        CoreEvent event{};
        event.type = EventType::Claim;
        event.utterance_id = candidate.id;
        event.absolute_sample = candidate.trigger;
        event.block_rms = candidate_first_foreground;
        event.silence_threshold = candidate.silence_threshold;
        event.message = "VAD_CANDIDATE";
        emit(event);
    }

    void cancel_provisional_candidate() {
        release_candidate_storage();
        candidate = Candidate{};
        candidate_provisional = false;
        candidate_confirmation_blocks = 0;
        lifecycle = Lifecycle::Armed;
    }

    void finish_candidate_log(const CoreEvent& event) {
        if (candidate_sink_open && candidate_sink.finish) {
            candidate_sink.finish(candidate_sink.user, event);
        }
        candidate_sink_open = false;
    }

    void stream_candidate_log() {
        // Capture mode saves the full sealed envelope and the exact model
        // input in one slot. The production profile has no candidate sink.
#if defined(CRESCENDO_PAIRED_CAPTURE) && CRESCENDO_PAIRED_CAPTURE
        const uint32_t saved_samples = static_cast<uint32_t>(
            candidate.end - candidate.start +
            candidate.model_end - candidate.model_start);
#else
        const uint32_t saved_samples = static_cast<uint32_t>(
            candidate.model_end - candidate.model_start);
#endif
        candidate_sink_open = candidate_sink.begin
            ? candidate_sink.begin(
                candidate_sink.user, candidate.id, kSampleRate,
                saved_samples)
            : false;
        if (!candidate_sink_open || !candidate_sink.write) return;
        constexpr int kLogChunkSamples = 2048;  // one 4 KiB flash write
        std::array<int16_t, kLogChunkSamples> chunk{};
        const auto write_slice = [&](uint64_t start, uint64_t end) -> bool {
            const int samples = static_cast<int>(end - start);
            const RingSlice source = make_ring_slice(static_cast<int64_t>(start), samples);
            if (source.samples != samples) return false;
            for (int position = 0; position < samples;) {
                const int count = std::min(kLogChunkSamples, samples - position);
                for (int i = 0; i < count; ++i) {
                    chunk[static_cast<size_t>(i)] =
                        read_ring_slice(&source, position + i);
                }
                if (!candidate_sink.write(candidate_sink.user, chunk.data(), count)) {
                    return false;
                }
                position += count;
            }
            return true;
        };
#if defined(CRESCENDO_PAIRED_CAPTURE) && CRESCENDO_PAIRED_CAPTURE
        if (!write_slice(candidate.start, candidate.end)) {
            candidate_sink_open = false;
            return;
        }
#endif
        if (!write_slice(candidate.model_start, candidate.model_end)) {
            candidate_sink_open = false;
        }
    }

    void persist_candidate_log(const CoreEvent& event) {
        stream_candidate_log();
        finish_candidate_log(event);
    }

    void populate_evidence(CoreEvent& event, const Int8CandidateResult& verdict) {
        event.v615_student_score = verdict.score;
        event.v615_student_margin = verdict.margin;
        event.global_score = verdict.global_score;
        event.temporal_score = verdict.temporal_score;
        event.phonetic_score = verdict.phonetic_score;
        event.joint_score = verdict.joint_score;
        event.multiview_score = verdict.multiview_score;
        event.pclr_median = verdict.pclr_median;
        event.saturated_values = verdict.saturated_values;
        event.original_wake = verdict.original_wake;
        event.multiview_wake = verdict.multiview_wake;
        event.total_state_frames = static_cast<float>(verdict.frames);
        event.candidate_samples = static_cast<uint32_t>(
            candidate.model_end - candidate.model_start);
        event.raw_candidate_samples = static_cast<uint32_t>(
            candidate.end - candidate.start);
        event.model_head_trimmed_samples = static_cast<uint32_t>(
            candidate.model_start - candidate.start);
        event.model_tail_trimmed_samples = static_cast<uint32_t>(
            candidate.end - candidate.model_end);
        event.model_start_sample = candidate.model_start;
        event.candidate_start_sample = candidate.start;
        event.candidate_trigger_sample = candidate.trigger;
        event.candidate_trailing_samples = static_cast<uint32_t>(
            std::max(0, candidate.trailing_silence));
        event.candidate_end_reason = candidate.end_reason;
        event.margins = verdict.state_margins;
    }

    void finish_reject(const Int8CandidateResult& verdict, const char* message,
                       uint32_t input_hash_before = 0,
                       uint32_t input_hash_after = 0) {
        ++counters.rejects;
        CoreEvent event{};
        event.type = EventType::Reject;
        event.utterance_id = candidate.id;
        event.absolute_sample = candidate.end;
        populate_evidence(event, verdict);
        event.model_input_hash_before = input_hash_before;
        event.model_input_hash_after = input_hash_after;
        event.model_input_stable = input_hash_before == input_hash_after;
        event.message = message;
        emit(event);
        lifecycle = Lifecycle::WaitFreshSilence;
        activity_blocks = 0;
        fresh_silence_samples = 0;
        // Persistence is deliberately after the externally visible verdict.
        persist_candidate_log(event);
        release_candidate_storage();
    }

    void arm_command(uint64_t wake_end_sample) {
        aligned_wake_end_sample = std::clamp(
            wake_end_sample, candidate.start, candidate.end);
        command_armed_sample = candidate.end;
        command_wait_started_sample = 0;
        command_wait_started_us = 0;
        command_start_sample = ring_total;
        command_samples = 0;
        command_trailing = 0;
        command_activity_blocks = 0;
        command_first_active_sample = 0;
        command_sink_open = false;
        command_feedback_emitted = true;
        command_speech_seen = false;
        lifecycle = Lifecycle::CommandAwaitSpeech;

        // The platform callback synchronously obtains the ASR ACK and plays the
        // readiness beep. It also establishes the post-beep capture boundary.
        CoreEvent armed{};
        armed.type = EventType::CommandArmed;
        armed.utterance_id = candidate.id;
        armed.absolute_sample = ring_total;
        armed.silence_threshold = command_threshold();
        armed.message = "WAKE_LISTEN";
        emit(armed);

        command_wait_started_sample = ring_total;
        command_wait_started_us = stage_clock_us();
        command_sink_open = sink.begin
            ? sink.begin(sink.user, candidate.id, kSampleRate) : true;
        if (!command_sink_open) {
            end_command(CommandEndReason::NoSpeech);
            return;
        }
        lifecycle = Lifecycle::CommandRecording;
        CoreEvent started{};
        started.type = EventType::CommandStarted;
        started.utterance_id = candidate.id;
        started.absolute_sample = ring_total;
        started.command_samples = 0;
        started.message = "COMMAND_POST_BEEP_STREAMING";
        emit(started);
    }

    void memory_stage(const char* message) {
        CoreEvent event{};
        event.type = EventType::MemoryStage;
        event.utterance_id = candidate.id;
        event.absolute_sample = ring_total;
        event.message = message;
        emit(event);
    }

    void release_feature_arena_if_full() {
#if (defined(CRESCENDO_FULL_SHARED) && CRESCENDO_FULL_SHARED) || \
    (defined(CRESCENDO_SUB250K) && CRESCENDO_SUB250K)
        std::vector<float>().swap(feature_scratch);
#endif
    }

    struct CanonicalModelWindow {
        uint64_t start = 0;
        uint64_t end = 0;
        float local_background = 0.0f;
        float peak_foreground = 0.0f;
        float activity_threshold = 0.0f;
        bool valid = false;
    };

    CanonicalModelWindow canonical_model_window() const {
        CanonicalModelWindow out{};
        if (candidate.end <= candidate.start) return out;
        const int raw_samples = static_cast<int>(candidate.end - candidate.start);
        const RingSlice source = make_ring_slice(
            static_cast<int64_t>(candidate.start), raw_samples);
        if (source.samples != raw_samples) return out;
        const int trigger_offset = static_cast<int>(std::clamp<uint64_t>(
            candidate.trigger - candidate.start, 0,
            static_cast<uint64_t>(raw_samples)));
        const WakeWindowSelection selected = select_wake_window(
            raw_samples, trigger_offset,
            [&](int index) { return read_ring_slice(&source, index); });
        if (!selected.valid) return out;
        out.start = candidate.start + static_cast<uint64_t>(selected.start);
        out.end = candidate.start + static_cast<uint64_t>(selected.end);
        out.local_background = selected.local_background;
        out.peak_foreground = selected.peak_foreground;
        out.activity_threshold = selected.activity_threshold;
        out.valid = true;
        return out;
    }

    void verify_candidate(bool provisional_prefix = false) {
        lifecycle = Lifecycle::Verifying;
        const uint32_t raw_candidate_samples = static_cast<uint32_t>(
            candidate.end - candidate.start);
        // Capture wide, infer narrow. The live VAD only seals a wide envelope.
        // Reconstruct the actual utterance window from the sealed PCM using the
        // candidate's own pre-trigger background. This preserves weak
        // CRESCENDO syllables without letting either the permissive trigger or
        // the accumulated live-silence counter dictate model alignment.
        const CanonicalModelWindow canonical = canonical_model_window();
        candidate.model_start = canonical.valid ? canonical.start : candidate.start;
        candidate.model_end = canonical.valid ? canonical.end : candidate.end;
        const uint32_t inference_head_trim = static_cast<uint32_t>(
            candidate.model_start - candidate.start);
        const uint32_t inference_tail_trim = static_cast<uint32_t>(
            candidate.end - candidate.model_end);
        CoreEvent verify{};
        verify.type = EventType::Verify;
        verify.utterance_id = candidate.id;
        verify.absolute_sample = candidate.end;
        verify.candidate_samples = static_cast<uint32_t>(
            candidate.model_end - candidate.model_start);
        verify.raw_candidate_samples = raw_candidate_samples;
        verify.model_head_trimmed_samples = inference_head_trim;
        verify.model_tail_trimmed_samples = inference_tail_trim;
        verify.model_start_sample = candidate.model_start;
        verify.canonical_background_rms = canonical.local_background;
        verify.canonical_peak_foreground = canonical.peak_foreground;
        verify.canonical_activity_threshold = canonical.activity_threshold;
        verify.candidate_start_sample = candidate.start;
        verify.candidate_trigger_sample = candidate.trigger;
        verify.candidate_trailing_samples = static_cast<uint32_t>(
            std::max(0, candidate.trailing_silence));
        verify.candidate_end_reason = candidate.end_reason;
        verify.message = provisional_prefix
            ? "ROLLING_PREFIX_JOINT_FUSION" : "INT8_JOINT_FUSION";
        emit(verify);

        const int candidate_samples = static_cast<int>(
            candidate.model_end - candidate.model_start);
        const RingSlice inference = make_ring_slice(
            static_cast<int64_t>(candidate.model_start), candidate_samples);
        const bool audit_model_input = candidate_sink.begin != nullptr;
        const uint32_t input_hash_before = audit_model_input
            ? hash_ring_slice(inference) : 0;
        int frames = 0;
        FrontendMetadata frontend_metadata{};
        // SUB250K intentionally does not reserve the maximum normalized tensor.
        // The frontend allocates only the exact frame count. Progressive PCM
        // retirement is safe only for final production verification: a prefix
        // rejection must retain its PCM for the later 1.35 s decision, and the
        // candidate-audit path hashes the original PCM after preprocessing.
        RetireContext retire_context{this, inference.first_index};
        const bool progressive_retire = !provisional_prefix && !audit_model_input;
        uint64_t stage_started_us = stage_clock_us();
        const bool frontend_ok = progressive_retire
            ? exact_live_preprocess_pcm16_reader_retiring(
                &Impl::read_ring_slice, &inference, candidate_samples,
                feature_scratch, frames, &frontend_metadata,
                &Impl::retire_ring_slice_prefix, &retire_context)
            : exact_live_preprocess_pcm16_reader(
                &Impl::read_ring_slice, &inference, candidate_samples,
                feature_scratch, frames, &frontend_metadata);
        if (!frontend_ok) {
            if (provisional_prefix) {
                CoreEvent deferred = verify;
                deferred.type = EventType::ProbeDeferred;
                deferred.message = "PREFIX_FRONTEND_NEEDS_MORE_CONTEXT";
                emit(deferred);
                lifecycle = Lifecycle::WakeCapturing;
                candidate.end = 0;
                candidate.model_start = 0;
                candidate.model_end = 0;
                candidate.end_reason = "unset";
                release_feature_arena_if_full();
                return;
            }
            release_feature_arena_if_full();
            finish_reject(
                Int8CandidateResult{}, "FRONTEND_REJECT", input_hash_before,
                audit_model_input ? hash_ring_slice(inference) : 0);
            return;
        }
        const uint32_t frontend_us = stage_elapsed_us(stage_started_us);
        memory_stage("frontend_complete_progressive_retire");
        // A final candidate has no future PCM reader in the beep-gated build.
        // Release its transient raw audio before the unchanged model executes,
        // allowing freshly captured blocks to use the same heap capacity.
        if (!provisional_prefix && candidate_sink.begin == nullptr) {
            release_candidate_storage();
            memory_stage("raw_pcm_retired");
        }
        const float duration = static_cast<float>(candidate_samples) / kSampleRate;
        stage_started_us = stage_clock_us();
        // For normal wake-length candidates the exact feature tensor is already
        // the largest model arena. Very short trimmed candidates can require a
        // slightly larger head scratch region; grow only in that rare case,
        // after final PCM retirement, so decision coverage stays identical.
        const size_t arena_floats = original_candidate_arena_floats(frames);
        Int8CandidateResult verdict{};
        memory_stage("model_start");
        if (arena_floats) {
            feature_scratch.resize(arena_floats);
            verdict = evaluate_original_candidate_consuming(
                feature_scratch.data(), feature_scratch.size(), frames, duration);
        }
        const uint32_t original_fusion_us = stage_elapsed_us(stage_started_us);
        memory_stage("model_end");
        release_feature_arena_if_full();
        // Optional multiview recovery is intentionally disabled in this build.
        // Keep the frozen original-view G/T/P fusion (including PCLR8) and its
        // thresholds untouched. A rejected prefix still requests more context;
        // a final rejection still follows the original rearm rules below.
        // Retain the existing event schema for monitors/verifiers: zero means
        // no multiview work was executed, not a measured inference duration.
        const uint32_t multiview_us = 0;

        CoreEvent event{};
        event.type = verdict.wake ? EventType::Wake : EventType::Reject;
        event.utterance_id = candidate.id;
        event.absolute_sample = candidate.end;
        populate_evidence(event, verdict);
        event.frontend_us = frontend_us;
        event.original_fusion_us = original_fusion_us;
        event.multiview_us = multiview_us;
        event.model_input_hash_before = input_hash_before;
        event.model_input_hash_after = audit_model_input
            ? hash_ring_slice(inference) : 0;
        event.model_input_stable = !audit_model_input ||
            event.model_input_hash_before == event.model_input_hash_after;
        uint64_t wake_end_sample = candidate.end;
        if (verdict.wake_end_frame >= 0) {
            const int relative_end = std::clamp(
                frontend_metadata.start_sample +
                    verdict.wake_end_frame * kHopSize + kWindowSize,
                0, candidate_samples);
            wake_end_sample = candidate.model_start + static_cast<uint64_t>(relative_end);
        }
        event.wake_end_sample = wake_end_sample;
        event.wake_end_frame = verdict.wake_end_frame;
        event.message = verdict.original_wake
            ? "V632_ORIGINAL_FUSION_WAKE"
            : (verdict.multiview_wake
                ? "V632_MULTIVIEW_FUSION_WAKE"
                : "V632_FUSION_REJECT");
        if (provisional_prefix && !verdict.wake) {
            event.type = EventType::ProbeDeferred;
            event.message = "PREFIX_REJECT_DEFERRED_FOR_CONTEXT";
            emit(event);
            lifecycle = Lifecycle::WakeCapturing;
            candidate.end = 0;
            candidate.model_start = 0;
            candidate.model_end = 0;
            candidate.end_reason = "unset";
            return;
        }
#if defined(CRESCENDO_PAIRED_CAPTURE) && CRESCENDO_PAIRED_CAPTURE
        // Finish flash persistence before playing the ASR-ready beep, so a
        // diagnostic write cannot interrupt a post-beep command recording.
        persist_candidate_log(event);
#endif
        if (verdict.wake) {
            ++counters.wakes;
            emit(event);
            arm_command(wake_end_sample);
        } else {
            ++counters.rejects;
            emit(event);
            lifecycle = Lifecycle::WaitFreshSilence;
            activity_blocks = 0;
            fresh_silence_samples = 0;
        }
        // Optional diagnostic persistence, when explicitly enabled, is the
        // final PCM consumer. Production measurement builds leave it disabled.
#if !defined(CRESCENDO_PAIRED_CAPTURE) || !CRESCENDO_PAIRED_CAPTURE
        persist_candidate_log(event);
#endif
        if (!(provisional_prefix && !verdict.wake)) {
            release_candidate_storage();
        }
    }

    void end_command(CommandEndReason reason) {
        const uint32_t trim = reason == CommandEndReason::TrailingSilence
            ? std::min(command_trailing, command_samples) : 0;
        if (command_sink_open && sink.end) {
            sink.end(sink.user, candidate.id, trim, reason);
        }
        command_sink_open = false;
        CoreEvent event{};
        event.type = reason == CommandEndReason::NoSpeech
            ? EventType::CommandTimeout : EventType::CommandEnded;
        event.utterance_id = candidate.id;
        event.absolute_sample = ring_total;
        event.command_samples = command_samples;
        event.trim_trailing_samples = trim;
        event.command_end_reason = reason;
        event.message = command_end_reason_name(reason);
        emit(event);
        if (reason != CommandEndReason::NoSpeech) ++counters.commands_saved;
        command_samples = 0;
        command_trailing = 0;
        command_speech_seen = false;
        lifecycle = Lifecycle::WaitFreshSilence;
        fresh_silence_samples = 0;
        activity_blocks = 0;
    }

    void process_command_block(const int16_t* pcm, float value) {
        if (lifecycle != Lifecycle::CommandRecording) return;
        if (sink.write && !sink.write(sink.user, pcm, kAudioBlockSamples)) {
            end_command(CommandEndReason::MaximumDuration);
            return;
        }
        command_samples += kAudioBlockSamples;
        if (value > command_start_threshold()) {
            command_speech_seen = true;
            command_trailing = 0;
        } else if (command_speech_seen) {
            command_trailing += kAudioBlockSamples;
        }
#ifdef ESP_PLATFORM
        if (!command_speech_seen && command_wait_started_us != 0 &&
            stage_clock_us() - command_wait_started_us >= kCommandWaitTimeoutUs) {
            end_command(CommandEndReason::NoSpeech);
            return;
        }
#else
        if (!command_speech_seen &&
            command_samples >= static_cast<uint32_t>(kCommandWaitTimeoutSamples)) {
            end_command(CommandEndReason::NoSpeech);
            return;
        }
#endif
        if (command_speech_seen &&
            command_samples >= static_cast<uint32_t>(kCommandMinSpeechSamples) &&
            command_trailing >= static_cast<uint32_t>(kCommandTrailingSilenceSamples)) {
            end_command(CommandEndReason::TrailingSilence);
        } else if (command_samples >= static_cast<uint32_t>(kCommandMaxSamples)) {
            end_command(CommandEndReason::MaximumDuration);
        }
    }

    void process_detector_block(float value, bool speech_marker) {
        if (lifecycle == Lifecycle::WakeCapturing) {
            if (candidate_provisional) {
                // First marker already opened exact PCM storage. A second
                // distinct 50 ms marker must arrive within the next 200 ms.
                ++candidate_confirmation_blocks;
                if (speech_marker) {
                    confirm_candidate();
                } else if (candidate_confirmation_blocks >= kSpeechConfirmBlocks) {
                    cancel_provisional_candidate();
                }
                return;
            }
            // Candidate boundaries are defined by AUDIO TIME, never by model
            // compute time. The candidate is completely sealed before the
            // expensive PCEN/G/T/P verification begins.
            candidate.trailing_silence = !noise_endpoint.continuing_speech()
                ? candidate.trailing_silence + kAudioBlockSamples : 0;
            const uint64_t captured = ring_total - candidate.start;
            const bool enough = captured >= static_cast<uint64_t>(kVadMinCandidateSamples);
            const bool ended_by_silence =
                enough && candidate.trailing_silence >= kVadTrailingSilenceSamples;
            const bool hit_capture_bound =
                captured >= static_cast<uint64_t>(kVadMaximumCaptureSamples);
            if (ended_by_silence || hit_capture_bound) {
                candidate.end = ring_total;
                candidate.end_reason = ended_by_silence
                    ? "trailing_silence" : "bounded_max_capture";
                verify_candidate();
            }
            return;
        }
        if (lifecycle == Lifecycle::WaitFreshSilence) {
            update_noise(value);
            if (!noise_endpoint.continuing_speech()) {
                fresh_silence_samples += kAudioBlockSamples;
            } else {
                fresh_silence_samples = 0;
            }
            if (fresh_silence_samples >= kFreshSilenceSamples) {
                lifecycle = Lifecycle::Armed;
                activity_blocks = 0;
                fresh_silence_samples = 0;
                CoreEvent event{};
                event.type = EventType::Rearmed;
                event.absolute_sample = ring_total;
                event.message = "FRESH_SILENCE_REARMED";
                emit(event);
            }
            return;
        }
        if (lifecycle != Lifecycle::Armed) return;
        update_noise(value);
        if (speech_marker) begin_candidate(foreground_rms(value));
    }

    bool speech_band_marker(const int16_t* pcm) {
        float full_power = 0.0f;
        float highpass_power = 0.0f;
        noise_endpoint.begin_block();
        for (int i = 0; i < kAudioBlockSamples; ++i) {
            const float x = pcm[i] * (1.0f / 32768.0f);
            const float y = kSpeechB0 * x + kSpeechB1 * speech_x1 +
                kSpeechB2 * speech_x2 - kSpeechA1 * speech_y1 -
                kSpeechA2 * speech_y2;
            speech_x2 = speech_x1;
            speech_x1 = x;
            speech_y2 = speech_y1;
            speech_y1 = y;
            full_power += x * x;
            highpass_power += y * y;
            noise_endpoint.sample(y);
        }
        noise_endpoint.end_block(kAudioBlockSamples);
        // Compare powers to avoid a square root on every 50 ms block.
        const float highpass_floor = kSpeechHighpassRms *
            kSpeechHighpassRms * kAudioBlockSamples;
        const float highpass_fraction =
            kSpeechHighpassFraction * kSpeechHighpassFraction;
        return highpass_power >= highpass_floor &&
            highpass_power >= highpass_fraction * full_power;
    }

    void process_block(const int16_t* pcm) {
        append_block(pcm);
        const float value = block_rms(pcm);
        const bool original_marker = speech_band_marker(pcm);
        const bool speech_marker = original_marker;  // Preserve the proven start gate.
        // Never train the background on an active candidate or a command.
        if (lifecycle == Lifecycle::Calibrating || lifecycle == Lifecycle::Armed ||
            lifecycle == Lifecycle::WaitFreshSilence) {
            noise_endpoint.learn(lifecycle == Lifecycle::Calibrating,
                                 original_marker && noise_endpoint.start_excess());
        }
        if (lifecycle == Lifecycle::Calibrating) {
            process_calibration_block(value);
        } else if (lifecycle == Lifecycle::CommandAwaitSpeech ||
            lifecycle == Lifecycle::CommandRecording) {
            process_command_block(pcm, value);
        } else {
            process_detector_block(value, speech_marker);
        }
    }

    void reset_after_audio_discontinuity() {
        // Missing PCM invalidates the active temporal candidate/command, but it
        // is not evidence that the microphone or room calibration changed.
        // Preserve the learned background model and fixed foreground START gate.
        if (command_sink_open && sink.end) {
            sink.end(sink.user, candidate.id, 0, CommandEndReason::MaximumDuration);
        }
        command_sink_open = false;
        candidate_sink_open = false;
        release_candidate_storage();
        std::fill(ring.begin(), ring.end(), 0);
        pending.fill(0);
        pending_count = 0;
        ring_write = 0;
        candidate = Candidate{};
        activity_blocks = 0;
        candidate_provisional = false;
        candidate_confirmation_blocks = 0;
        candidate_first_foreground = 0.0f;
        fresh_silence_samples = 0;
        command_armed_sample = 0;
        command_wait_started_sample = 0;
        command_wait_started_us = 0;
        aligned_wake_end_sample = 0;
        command_start_sample = 0;
        command_samples = 0;
        command_trailing = 0;
        command_activity_blocks = 0;
        command_first_active_sample = 0;
        command_feedback_emitted = false;
        command_speech_seen = false;
        eligibility_filter_ready = false;
        eligibility_previous_input = 0.0f;
        eligibility_previous_output = 0.0f;
        speech_x1 = speech_x2 = speech_y1 = speech_y2 = 0.0f;
        noise_endpoint.reset_filter();
#if (defined(CRESCENDO_FULL_SHARED) && CRESCENDO_FULL_SHARED) || \
    (defined(CRESCENDO_SUB250K) && CRESCENDO_SUB250K)
        std::vector<float>().swap(feature_scratch);
#endif
        // Require a fresh post-gap silence interval before arming again. The
        // rolling ring is now empty, so no candidate can span missing PCM.
        lifecycle = Lifecycle::WaitFreshSilence;
    }

    void reset_runtime() {
        std::fill(ring.begin(), ring.end(), 0);
        release_candidate_storage();
        pending.fill(0);
        pending_count = 0;
        ring_write = 0;
        ring_total = 0;
        counters = CoreStats{};
        lifecycle = Lifecycle::Calibrating;
        candidate = Candidate{};
        utterance_count = 0;
        noise_floor = 0.0005f;
        noise_deviation = 0.0001f;
        calibrated_start_threshold = kVadStartFloor;
        calibrated_release_threshold = kSilenceFloor;
        calibration_rms.fill(0.0f);
        calibration_blocks = 0;
        activity_blocks = 0;
        candidate_provisional = false;
        candidate_confirmation_blocks = 0;
        candidate_first_foreground = 0.0f;
        fresh_silence_samples = 0;
        command_armed_sample = 0;
        command_wait_started_sample = 0;
        command_wait_started_us = 0;
        aligned_wake_end_sample = 0;
        command_start_sample = 0;
        command_samples = 0;
        command_trailing = 0;
        command_activity_blocks = 0;
        command_first_active_sample = 0;
        command_sink_open = false;
        command_feedback_emitted = false;
        command_speech_seen = false;
        candidate_sink_open = false;
        eligibility_filter_ready = false;
        eligibility_previous_input = 0.0f;
        eligibility_previous_output = 0.0f;
        speech_x1 = speech_x2 = speech_y1 = speech_y2 = 0.0f;
        noise_endpoint = NoiseRelativeEndpoint{};
#if (defined(CRESCENDO_FULL_SHARED) && CRESCENDO_FULL_SHARED) || \
    (defined(CRESCENDO_SUB250K) && CRESCENDO_SUB250K)
        std::vector<float>().swap(feature_scratch);
#else
        feature_scratch.reserve(
            resource_budget::kMaximumNormalizedFrames * kMelBands);
#endif
    }
};

StreamingCore::StreamingCore() : impl_(new Impl()) {}
StreamingCore::~StreamingCore() = default;
bool StreamingCore::init(EventCallback callback, void* callback_user,
                         const CommandSink& command_sink,
                         const CandidateSink& candidate_sink) {
    impl_->callback = callback;
    impl_->callback_user = callback_user;
    impl_->sink = command_sink;
    impl_->candidate_sink = candidate_sink;
    impl_->reset_runtime();
    CoreEvent event{};
    event.type = EventType::Calibrating;
    event.calibration_seconds = 0;
    event.message = "BACKGROUND_CALIBRATING";
    impl_->emit(event);
    return true;
}
void StreamingCore::reset() {
    impl_->reset_runtime();
    CoreEvent event{};
    event.type = EventType::Calibrating;
    event.calibration_seconds = 0;
    event.message = "BACKGROUND_CALIBRATING";
    impl_->emit(event);
}
void StreamingCore::reset_after_audio_discontinuity() {
    impl_->reset_after_audio_discontinuity();
}
bool StreamingCore::push_pcm16(const int16_t* pcm, size_t samples) {
    if (pcm == nullptr && samples != 0) return false;
    size_t offset = 0;
    while (offset < samples) {
        const size_t available = kAudioBlockSamples - impl_->pending_count;
        const size_t take = std::min(available, samples - offset);
        std::copy(pcm + offset, pcm + offset + take,
                  impl_->pending.begin() + impl_->pending_count);
        impl_->pending_count += take;
        offset += take;
        if (impl_->pending_count == kAudioBlockSamples) {
            impl_->process_block(impl_->pending.data());
            impl_->pending_count = 0;
        }
    }
    return true;
}
CoreStats StreamingCore::stats() const { return impl_->counters; }
bool StreamingCore::command_busy() const {
    return impl_->lifecycle == Lifecycle::CommandAwaitSpeech ||
           impl_->lifecycle == Lifecycle::CommandRecording;
}

const char* event_type_name(EventType type) {
    switch (type) {
        case EventType::Calibrating: return "CALIBRATING";
        case EventType::CalibrationComplete: return "CALIBRATION_COMPLETE";
        case EventType::Listening: return "LISTENING";
        case EventType::Claim: return "CLAIM";
        case EventType::Verify: return "VERIFY";
        case EventType::ProbeDeferred: return "PROBE_DEFERRED";
        case EventType::Wake: return "WAKE";
        case EventType::Reject: return "REJECT";
        case EventType::CommandArmed: return "COMMAND_ARMED";
        case EventType::CommandStarted: return "COMMAND_STARTED";
        case EventType::CommandEnded: return "COMMAND_ENDED";
        case EventType::CommandTimeout: return "COMMAND_TIMEOUT";
        case EventType::Rearmed: return "REARMED";
        case EventType::MemoryStage: return "MEMORY_STAGE";
        case EventType::Error: return "ERROR";
    }
    return "UNKNOWN";
}
const char* command_end_reason_name(CommandEndReason reason) {
    switch (reason) {
        case CommandEndReason::TrailingSilence: return "trailing_silence";
        case CommandEndReason::MaximumDuration: return "maximum_duration";
        case CommandEndReason::NoSpeech: return "no_speech";
    }
    return "unknown";
}

}  // namespace crescendo
