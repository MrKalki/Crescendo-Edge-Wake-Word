#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "crescendo_config.h"

namespace crescendo {

// Materialize the fixed activation lookup table before realtime capture.
// Calling this more than once is harmless.
void initialize_model_runtime();

constexpr int kStudentTemporalBins = 8;
constexpr int kStudentEmbeddingSize = kStudentTemporalBins * kChannels * 2;

struct ModelWeights {
    const float* stem_weight;
    const float* stem_bias;
    std::array<const float*, 4> dw_weight;
    std::array<const float*, 4> dw_bias;
    std::array<const float*, 4> pw_weight;
    std::array<const float*, 4> pw_bias;
    const float* head_weight;
    const float* head_bias;
};

struct StateEvidence {
    bool valid = false;
    std::array<float, 5> margins{};
    std::array<float, 5> counts{};
};

struct CascadeResult {
    bool pass = false;
    std::array<bool, 6> flags{};
    float early_mean = 0.0f;
    float late_mean = 0.0f;
    float maturation_delta = 0.0f;
    float min_late_margin = 0.0f;
    float total_frames = 0.0f;
    float terminal_delta_frames = 0.0f;
};

bool run_model(
    const ModelWeights& model,
    const float* features,
    int frames,
    std::vector<float>& logits);

// Runs the frozen A3 acoustic model and exports a fixed-size, time-pooled
// representation of its last hidden layer. Each temporal bin contains the
// per-channel mean followed by the per-channel maximum. This is the compact
// input used by the ESP32 V6.1.5 teacher-distilled student.
bool run_model_with_embedding(
    const ModelWeights& model,
    const float* features,
    int frames,
    std::vector<float>& logits,
    std::array<float, kStudentEmbeddingSize>& embedding);

float ctc_evidence_score(const float* logits, int frames);
StateEvidence forced_state_evidence(const float* logits, int frames);
CascadeResult evaluate_cascade(const std::array<float, 5>& margins,
                               const std::array<float, 5>& counts,
                               bool valid = true);

}  // namespace crescendo
