#pragma once

#include <cstddef>
#include <cstdint>

#include "crescendo_config.h"
namespace crescendo {
namespace resource_budget {

// No-multiview measurement build. The FreeRTOS queue stores pointers only;
// 50 ms PCM payload blocks are allocated in PSRAM on demand. Forty-eight descriptor
// slots provide a 2.4 s verification backlog without reserving that payload at
// idle. This is intentionally a robustness-first bound; peak shaving follows
// after recall/capture is re-established on hardware.
constexpr size_t kInternalLimitBytes = 256u * 1024u;
constexpr size_t kPsramQueueLimitBytes = 80u * 1024u;
#if defined(CRESCENDO_VERIFICATION_LOCKOUT) && CRESCENDO_VERIFICATION_LOCKOUT
// Direct-verify measurement profile: current sealed candidate remains exact,
// while new microphone audio is intentionally ignored during model inference.
// These six slots cover short task/transport scheduling bursts outside verify.
constexpr int kAudioQueueBlocks = 6;    // 300 ms; no verification backlog
#else
constexpr int kAudioQueueBlocks = 48;   // 2.40 s contingent verification backlog
#endif
constexpr int kAudioTaskStackBytes = 8192;
constexpr int kDetectorTaskStackBytes = 16384;  // restored after prefix-verification IWDT reset in 12 KiB test build
constexpr int kCommandTransportTaskStackBytes = 4096;  // connection service only; audio sends inline
constexpr int kCommandTransportQueueBlocks = 0;   // no duplicate command PCM queue
constexpr size_t kCommandTransportQueueItemBytes = 1624;
constexpr size_t kCommandTransportQueueBytes = 0;
constexpr size_t kCommandTransportQueueLimitBytes = 8u * 1024u;
// Binary Wi-Fi transport sends the existing 50 ms PCM block directly. The
// former 2.3 KiB Base64 line buffer is no longer allocated.
constexpr size_t kCommandTransportEncodeScratchBytes = 0;
// This is the DMA geometry that produced the clean high-16-bit probe stream.
constexpr int kI2sDmaDescriptors = 8;
constexpr int kI2sDmaFrames = 512;

constexpr int kMaximumCandidateSamples = 24000;
constexpr int kMaximumCandidateFrames =
    1 + (kMaximumCandidateSamples - kFftSize) / kHopSize;
constexpr int kMaximumNormalizedFrames =
    1 + (kPass1WindowSamples - kFftSize) / kHopSize;

constexpr size_t kRingBytes = kRingSamples * sizeof(int16_t);
#if defined(CRESCENDO_MEMORY_PROFILE_PHASE_A)
constexpr size_t kTransientCandidatePcmBytes =
    (kMaximumCandidateSamples - kRingSamples) * sizeof(int16_t);
#elif defined(CRESCENDO_MEMORY_PROFILE_PHASE_B) || defined(CRESCENDO_MEMORY_PROFILE_FULL) || defined(CRESCENDO_MEMORY_PROFILE_SUB250K)
// Rice spill has a raw-block fallback. This is a conservative capacity bound,
// not the expected occupied bytes; archived 1.35 s spill max was < 19 KiB.
constexpr size_t kTransientCandidatePcmBytes =
    (kMaximumCandidateSamples - kRingSamples) * sizeof(int16_t);
#else
constexpr size_t kTransientCandidatePcmBytes = kPass1WindowSamples * sizeof(int16_t);
#endif
constexpr size_t kCommandPreRollScratchBytes = 0;  // post-beep-only UX
constexpr size_t kFeatureBytes =
    kMaximumCandidateFrames * kMelBands * sizeof(float);
constexpr size_t kInt8InputBytes =
    0;  // aliases float arena after quantization
constexpr size_t kInt8HiddenBytes =
    0;  // aliases float arena after stem expansion
// The global classifier is accumulated directly from temporal bins; the old
// 4 KiB pooled-embedding array is no longer materialized.
constexpr size_t kEmbeddingBytes = 0;
constexpr size_t kTemporalTracebackBytes =
    0;  // packed traceback within arena tail
constexpr size_t kBaseLogitCacheBytes =
    0;  // logits within arena tail
// No separately reserved CTC/rate scratch in the no-multiview arena executor.
constexpr size_t kModelPersistentScratchBytes = 0;  // CTC scratch is stage-owned arena memory
constexpr size_t kCandidateStoreStateBytes = 1536;
constexpr size_t kPendingBlockBytes = kAudioBlockSamples * sizeof(int16_t);
constexpr size_t kAudioQueueItemBytes =
    kAudioBlockSamples * sizeof(int16_t) + sizeof(uint64_t);
constexpr size_t kQueuePayloadBytes =
    kAudioQueueBlocks * kAudioQueueItemBytes;
constexpr size_t kTaskStackBytes =
    kAudioTaskStackBytes + kDetectorTaskStackBytes +
    kCommandTransportTaskStackBytes;
constexpr size_t kI2sDmaPayloadBytes =
    kI2sDmaDescriptors * kI2sDmaFrames * sizeof(int32_t);
constexpr size_t kContainerAndAlignmentReserveBytes = 16384;
constexpr size_t kHannTableBytes = kWindowSize * sizeof(float);
#if defined(CRESCENDO_MEMORY_PROFILE_PHASE_B) || defined(CRESCENDO_MEMORY_PROFILE_FULL) || defined(CRESCENDO_MEMORY_PROFILE_SUB250K)
constexpr size_t kFftTwiddleTableBytes = 0;  // recomputed during candidate verification
#else
constexpr size_t kFftTwiddleTableBytes =
    (kFftSize - 1) * 2 * sizeof(float);
#endif
constexpr size_t kSiluTableBytes = 0;  // Fixed lookup table lives in flash.

constexpr size_t kDeclaredInternalPeakBytes =
    kRingBytes + kFeatureBytes + kInt8InputBytes + kInt8HiddenBytes +
    kEmbeddingBytes + kTemporalTracebackBytes + kCandidateStoreStateBytes +
    kBaseLogitCacheBytes + kModelPersistentScratchBytes +
    kCommandPreRollScratchBytes + kPendingBlockBytes +
    kCommandTransportEncodeScratchBytes +
    kTaskStackBytes +
    kI2sDmaPayloadBytes + kHannTableBytes + kFftTwiddleTableBytes +
    kSiluTableBytes + kContainerAndAlignmentReserveBytes;
constexpr size_t kDeclaredPeakBytes =
    kDeclaredInternalPeakBytes + kQueuePayloadBytes +
    kCommandTransportQueueBytes;

static_assert(kDeclaredInternalPeakBytes < kInternalLimitBytes,
              "CRESCENDO internal RAM budget exceeds the RT3 limit");
static_assert(kQueuePayloadBytes <= kPsramQueueLimitBytes,
              "CRESCENDO PSRAM audio queue exceeds its RT3 limit");
static_assert(kCommandTransportQueueBytes <= kCommandTransportQueueLimitBytes,
              "CRESCENDO command transport queue exceeds its limit");

}  // namespace resource_budget
}  // namespace crescendo
