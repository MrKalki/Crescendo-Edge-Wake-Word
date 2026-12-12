#pragma once

#include "crescendo_model.h"

namespace crescendo {

extern const float kMelFilterbank[kMelBands * (kFftSize / 2 + 1)];
extern const ModelWeights kPass1Model;
extern const ModelWeights kPass2A3Model;
extern const char kPass1Sha256[];
extern const char kPass2Sha256[];

}  // namespace crescendo
