#pragma once
#include <cstdint>
namespace crescendo {
extern const int8_t kI8StemWeight[7680];
extern const float kI8StemScale[64];
extern const int8_t kI8Dw0Weight[320];
extern const float kI8Dw0Scale[64];
extern const int8_t kI8Pw0Weight[4096];
extern const float kI8Pw0Scale[64];
extern const int8_t kI8Dw1Weight[320];
extern const float kI8Dw1Scale[64];
extern const int8_t kI8Pw1Weight[4096];
extern const float kI8Pw1Scale[64];
extern const int8_t kI8Dw2Weight[320];
extern const float kI8Dw2Scale[64];
extern const int8_t kI8Pw2Weight[4096];
extern const float kI8Pw2Scale[64];
extern const int8_t kI8Dw3Weight[320];
extern const float kI8Dw3Scale[64];
extern const int8_t kI8Pw3Weight[4096];
extern const float kI8Pw3Scale[64];
extern const int8_t kI8HeadWeight[384];
extern const float kI8HeadScale[6];
extern const float kI8StemBias[64];
extern const float kI8Dw0Bias[64];
extern const float kI8Pw0Bias[64];
extern const float kI8Dw1Bias[64];
extern const float kI8Pw1Bias[64];
extern const float kI8Dw2Bias[64];
extern const float kI8Pw2Bias[64];
extern const float kI8Dw3Bias[64];
extern const float kI8Pw3Bias[64];
extern const float kI8HeadBias[6];
extern const float kI8SiluLut[1025];
extern const float kI8ClassifierMean[1025];
extern const float kI8ClassifierInverseScale[1025];
extern const float kI8ClassifierWeight[1025];
constexpr float kI8InputScale = 0.101694196f;
extern const float kI8ActivationScale[5];
extern const float kI8DepthwiseScale[4];
constexpr int kI8ClassifierInputs = 1025;
constexpr float kI8ClassifierBias = -0.208175289f;
constexpr float kI8ClassifierThreshold = 0.461712563f;
}
