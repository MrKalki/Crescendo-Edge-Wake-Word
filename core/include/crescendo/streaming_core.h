#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "crescendo_config.h"

namespace crescendo {

enum class EventType : uint8_t {
    Calibrating,
    CalibrationComplete,
    Listening,
    Claim,
    Verify,
    ProbeDeferred,
    Wake,
    Reject,
    CommandArmed,
    CommandStarted,
    CommandEnded,
    CommandTimeout,
    Rearmed,
    MemoryStage,
    Error,
};

enum class CommandEndReason : uint8_t {
    TrailingSilence,
    MaximumDuration,
    NoSpeech,
};

struct CoreEvent {
    EventType type = EventType::Listening;
    uint32_t utterance_id = 0;
    uint64_t absolute_sample = 0;
    float proposal_score = 0.0f;
    float scalar_median = 0.0f;
    float block_rms = 0.0f;
    float silence_threshold = 0.0f;
    float total_state_frames = 0.0f;
    float v615_student_score = 0.0f;
    float v615_student_margin = 0.0f;
    float global_score = 0.0f;
    float temporal_score = 0.0f;
    float phonetic_score = 0.0f;
    float joint_score = 0.0f;
    float multiview_score = 0.0f;
    float pclr_median = 0.0f;
    uint32_t saturated_values = 0;
    uint32_t frontend_us = 0;
    uint32_t original_fusion_us = 0;
    uint32_t multiview_us = 0;
    uint32_t calibration_seconds = 0;
    float background_rms = 0.0f;
    float activity_threshold = 0.0f;
    uint32_t candidate_samples = 0;
    uint32_t raw_candidate_samples = 0;
    uint32_t model_head_trimmed_samples = 0;
    uint32_t model_tail_trimmed_samples = 0;
    uint64_t model_start_sample = 0;
    float canonical_background_rms = 0.0f;
    float canonical_peak_foreground = 0.0f;
    float canonical_activity_threshold = 0.0f;
    uint64_t candidate_start_sample = 0;
    uint64_t candidate_trigger_sample = 0;
    uint32_t candidate_trailing_samples = 0;
    const char* candidate_end_reason = nullptr;
    uint32_t model_input_hash_before = 0;
    uint32_t model_input_hash_after = 0;
    bool model_input_stable = true;
    uint64_t wake_end_sample = 0;
    int32_t wake_end_frame = -1;
    bool original_wake = false;
    bool multiview_wake = false;
    bool v52_cascade_accepted = false;
    std::array<float, 5> margins{};
    std::array<bool, 6> cascade_flags{};
    uint32_t command_samples = 0;
    uint32_t trim_trailing_samples = 0;
    CommandEndReason command_end_reason = CommandEndReason::TrailingSilence;
    const char* message = nullptr;
};

using EventCallback = void (*)(void* user, const CoreEvent& event);

// The command sink keeps capture and endpointing independent of the ESP32
// destination adapter. This firmware reports command length over serial; a
// transport can be added without changing detector decisions.
struct CommandSink {
    void* user = nullptr;
    bool (*begin)(void* user, uint32_t utterance_id, int sample_rate) = nullptr;
    bool (*write)(void* user, const int16_t* pcm, size_t samples) = nullptr;
    void (*end)(void* user, uint32_t utterance_id,
                uint32_t trim_trailing_samples,
                CommandEndReason reason) = nullptr;
};

// ESP32 adapter used to persist every proposed wake-word candidate. The core
// streams directly from its ring in small chunks, so logging does not allocate
// a second candidate-audio buffer.
struct CandidateSink {
    void* user = nullptr;
    bool (*begin)(void* user, uint32_t utterance_id, int sample_rate,
                  uint32_t samples) = nullptr;
    bool (*write)(void* user, const int16_t* pcm, size_t samples) = nullptr;
    void (*finish)(void* user, const CoreEvent& decision) = nullptr;
};

struct CoreStats {
    uint32_t proposals = 0;
    uint32_t wakes = 0;
    uint32_t rejects = 0;
    uint32_t commands_saved = 0;
    uint64_t samples_seen = 0;
};

class StreamingCore {
public:
    StreamingCore();
    ~StreamingCore();

    StreamingCore(const StreamingCore&) = delete;
    StreamingCore& operator=(const StreamingCore&) = delete;

    bool init(EventCallback callback, void* callback_user,
              const CommandSink& command_sink,
              const CandidateSink& candidate_sink = CandidateSink{});
    void reset();
    // Drop transient candidate/command state after missing PCM while preserving
    // a healthy background calibration and the fixed wake eligibility gates.
    void reset_after_audio_discontinuity();

    // Accepts arbitrary PCM16 block sizes. Internally the exact frozen runtime
    // advances in 50 ms / 800-sample blocks.
    bool push_pcm16(const int16_t* pcm, size_t samples);

    CoreStats stats() const;
    bool command_busy() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

const char* event_type_name(EventType type);
const char* command_end_reason_name(CommandEndReason reason);

}  // namespace crescendo
