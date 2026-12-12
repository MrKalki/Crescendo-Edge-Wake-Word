#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace crescendo {
// Boundary analysis only. No PCM modification or audio allocation. Input is
// the existing 300 Hz high-pass sample used for wake eligibility.
class NoiseRelativeEndpoint {
public:
    void reset_filter() { low_ = wide_ = 0.0f; }
    void begin_block() { power_.fill(0.0f); }
    void sample(float x) {
        // One-pole splits at approximately 700 and 2200 Hz, Fs=16 kHz.
        low_ += 0.240337f * (x - low_);
        wide_ += 0.578489f * (x - wide_);
        const float bands[3] = {low_, wide_ - low_, x - wide_};
        for (int b=0; b<3; ++b) power_[b] += bands[b]*bands[b];
    }
    void end_block(int samples) {
        for (float& p : power_) p /= samples;
    }
    bool start_excess() const { return excess(2.25f, 4.0f, 0.006f); }
    bool continuing_speech() const { return excess(1.45f, 2.0f, 0.0025f); }
    void learn(bool calibration, bool speech_marker) {
        if (!ready_) { noise_=power_; ready_=true; return; }
        // Calibration assumes quiet as before. Outside calibration, strong
        // foreground never updates the reference. Candidate/command callers
        // do not call learn at all, so their background remains frozen.
        if (!calibration && speech_marker) return;
        for (int b=0; b<3; ++b) {
            const float old=noise_[b];
            const float alpha=calibration ? 0.04f : (power_[b]<old ? 0.04f : 0.002f);
            const float delta=power_[b]-old;
            // Bound upward adaptation so a brief sound cannot erase speech.
            const float rise=calibration ? delta : std::min(delta,std::max(old,1.0e-6f));
            noise_[b]=std::max(1.0e-10f,old+alpha*rise);
            deviation_[b]=(1.0f-alpha)*deviation_[b]+alpha*std::min(std::fabs(delta),std::max(old,1.0e-6f));
        }
    }
private:
    bool excess(float ratio,float deviations,float floor) const {
        for (int b=0; b<3; ++b) {
            const float threshold=noise_[b]+std::max({(ratio-1.0f)*noise_[b],deviations*deviation_[b],floor*floor});
            if (power_[b]>threshold) return true;
        }
        return false;
    }
    std::array<float,3> power_{};
    std::array<float,3> noise_{};
    std::array<float,3> deviation_{};
    float low_=0.0f,wide_=0.0f;
    bool ready_=false;
};
static_assert(sizeof(NoiseRelativeEndpoint)<=64,"Endpoint must not allocate a PCM buffer");
} // namespace crescendo
