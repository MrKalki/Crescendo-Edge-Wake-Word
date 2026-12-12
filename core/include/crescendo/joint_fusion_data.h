#pragma once
#include <cstdint>
namespace crescendo {
constexpr int kPclrContext = 384;
constexpr int kPclrHidden = 128;
constexpr int kPclrClasses = 9;
constexpr int kPclrEvidence = 25;
extern const float kPclrInputMean[384];
extern const float kPclrInputScale[384];
extern const int8_t kPclrLayer0Weight[49152];
extern const float kPclrLayer0WeightScale[128];
extern const float kPclrLayer0Bias[128];
extern const int8_t kPclrLayer1Weight[1152];
extern const float kPclrLayer1WeightScale[9];
extern const float kPclrLayer1Bias[9];
extern const float kPclrActivationScale[2];
extern const float kGlobalMean[3];
extern const float kGlobalScale[3];
extern const float kGlobalWeight[3];
extern const float kGlobalBias[1];
extern const float kTemporalMean[14];
extern const float kTemporalScale[14];
extern const float kTemporalWeight[14];
extern const float kTemporalBias[1];
extern const float kPhoneticMean[25];
extern const float kPhoneticScale[25];
extern const float kPhoneticWeight[25];
extern const float kPhoneticBias[1];
constexpr float kJointGlobalWeight = 0.50f;
constexpr float kJointTemporalWeight = 0.35f;
constexpr float kJointPhoneticWeight = 0.15f;
constexpr float kJointThreshold = 0.440115281f;
constexpr float kMultiviewGlobalWeight = 0.2925f;
constexpr float kMultiviewTemporalWeight = 0.1575f;
constexpr float kMultiviewPhoneticWeight = 0.55f;
constexpr float kMultiviewThreshold = 0.099542119f;
}  // namespace crescendo
