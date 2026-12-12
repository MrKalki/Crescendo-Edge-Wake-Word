#pragma once

#include <cstddef>

namespace crescendo {

constexpr int kSampleRate = 16000;
constexpr int kFftSize = 512;
constexpr int kWindowSize = 400;
constexpr int kHopSize = 160;
constexpr int kMelBands = 24;
constexpr int kChannels = 64;
constexpr int kClasses = 6;

constexpr float kProposalThreshold = -0.046839408576488495f;
constexpr float kRmsGate = 0.0015f;
constexpr float kSilenceFloor = 0.0015f;
constexpr float kSilenceCeiling = 0.0200f;
constexpr float kNoiseMultiplier = 2.5f;

constexpr int kAudioBlockSamples = 800;       // 50 ms
constexpr int kPass1WindowSamples = 21600;    // 1.35 s
constexpr int kPass1HopSamples = 1600;        // 100 ms
// Frozen V6.1.5 timing. The embedded implementation reads this history
// directly from the ring, so no duplicate candidate-audio buffer is needed.
constexpr int kCandidatePreSamples = 32000;   // 2.00 s
constexpr int kMinPostSamples = 7200;         // 0.45 s
constexpr int kEosSilenceSamples = 3200;      // 0.20 s
constexpr int kMaxPostSamples = 18400;        // 1.15 s
constexpr int kRearmSilenceSamples = 4000;    // 0.25 s
constexpr int kNoiseLookbackSamples = 19200;  // 1.20 s
constexpr int kNoiseExcludeRecent = 2400;     // 0.15 s
constexpr int kRingSamples = 4800;            // 0.30 s rolling pre-roll only; candidate PCM is transient

// Post-wake command capture. The detector emits WAKE first; the platform may
// play a short acknowledgement tone while the guard interval is active.
constexpr int kFeedbackGuardSamples = 3200;       // 0.20 s
constexpr int kCommandPreRollSamples = 1600;      // 0.10 s
constexpr int kCommandMinSpeechSamples = 4800;    // 0.30 s
constexpr int kCommandTrailingSilenceSamples = 9600;   // 0.60 s
// Native/non-ESP fallback for the post-feedback command wait.  ESP32 uses a
// wall-clock deadline so detector backlog can never make the audible wait
// expire faster than the user experiences it.
constexpr int kCommandWaitTimeoutSamples = 48000;      // 3.00 s
constexpr int kCommandMaxSamples = 240000;        // 15.00 s
constexpr float kCommandActivityMultiplier = 1.25f;

constexpr float kMinTotalStateFrames = 10.0f;
constexpr float kStrongLateMargin = 2.2f;
constexpr float kCompletionRescueFrames = 10.0f;

}  // namespace crescendo
