#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "crescendo_config.h"

namespace crescendo {

// Materialize the fixed frontend lookup tables before a realtime audio source
// is started. Calling this more than once is harmless.
void initialize_frontend_runtime();

struct FrontendMetadata {
    int start_sample = 0;
    int end_sample = 0;
};

bool exact_live_preprocess(const float* audio, int samples,
                           std::vector<float>& features, int& frames);

// PCM16 variant used by the resource-bounded embedded path. It preserves the
// float frontend semantics without first allocating a full float audio copy.
bool exact_live_preprocess_pcm16(const int16_t* audio, int samples,
                                 std::vector<float>& features, int& frames);

// Allocation-free audio view used by the ring-buffered embedded runtime.
// The reader must return sample[index] for 0 <= index < samples.
using Pcm16Reader = int16_t (*)(const void* context, int index);
// Optional final-verification retirement hook. The frontend calls this only
// after it has completed every future PCM read below retire_before_sample.
// Callers that may need the PCM again (for example the 1.00 s prefix/defer
// path or candidate persistence/audit) must continue using the original API.
using Pcm16Retire = void (*)(void* context, int retire_before_sample);

bool exact_live_preprocess_pcm16_reader(
    Pcm16Reader reader, const void* context, int samples,
    std::vector<float>& features, int& frames,
    FrontendMetadata* metadata = nullptr);

bool exact_live_preprocess_pcm16_reader_retiring(
    Pcm16Reader reader, const void* context, int samples,
    std::vector<float>& features, int& frames,
    FrontendMetadata* metadata, Pcm16Retire retire, void* retire_context);

struct SegmentRange {
    int start = 0;
    int end = 0;
    bool valid = false;
};

SegmentRange isolate_triggered_utterance(const float* audio, int samples,
                                         int trigger_index, float top_db,
                                         float padding_s,
                                         float merge_gap_s = 0.35f,
                                         float min_speech_s = 0.18f,
                                         float max_candidate_s = 4.0f);

SegmentRange isolate_triggered_utterance_pcm16(
    const int16_t* audio, int samples, int trigger_index, float top_db,
    float padding_s, float merge_gap_s = 0.35f,
    float min_speech_s = 0.18f, float max_candidate_s = 4.0f);

SegmentRange isolate_triggered_utterance_pcm16_reader(
    Pcm16Reader reader, const void* context, int samples, int trigger_index,
    float top_db, float padding_s, float merge_gap_s = 0.35f,
    float min_speech_s = 0.18f, float max_candidate_s = 4.0f);

float rms(const float* x, int n);
float rms_pcm16(const int16_t* x, int n);

}  // namespace crescendo
