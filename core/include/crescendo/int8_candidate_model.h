#pragma once

#include <array>
#include <cstdint>
#include <cstddef>
#include <vector>

namespace crescendo {

struct Int8CandidateResult {
    bool valid = false;
    bool wake = false;
    bool original_wake = false;
    bool multiview_wake = false;
    float score = 0.0f;       // final selected fusion score
    float margin = 0.0f;      // score minus its controlling threshold
    float global_score = 0.0f;
    float temporal_score = 0.0f;
    float phonetic_score = 0.0f;
    float joint_score = 0.0f;
    float multiview_score = 0.0f;
    float pclr_median = 0.0f;
    int frames = 0;
    int wake_end_frame = -1;
    uint32_t saturated_values = 0;
    std::array<float, 5> state_margins{};
    std::array<float, 5> state_counts{};
};

// Establish the admitted frame bound before I2S starts. The caller reserves
// the sole float arena; the consuming executor does not allocate.
void initialize_int8_candidate_runtime(int maximum_frames);

#if !defined(ESP_PLATFORM)
// Non-destructive host comparison adapter. Not included in the device build.
Int8CandidateResult evaluate_original_candidate(
    const float* features, int frames, float duration_seconds);
#endif

// Storage required for an exact original-view evaluation. Returns 0 for
// unsupported sizes. The live no-multiview pipeline initializes at 132 frames.
size_t original_candidate_arena_floats(int frames) noexcept;

// Destructive, allocation-free executor. The first frames*24 floats initially
// hold the unchanged frontend output; after return the arena is scratch, NOT
// preserved features. storage_floats counts LIVE float objects, not capacity.
// Not reentrant. PCM retry history is separate and MUST remain protected.
Int8CandidateResult evaluate_original_candidate_consuming(
    float* features, size_t storage_floats, int frames, float duration_seconds);

} // namespace crescendo
