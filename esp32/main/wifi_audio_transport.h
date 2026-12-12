#pragma once

#include <cstddef>
#include <cstdint>

namespace crescendo::wifi_transport {

// Runs in the dedicated transport task. Wi-Fi association is maintained while
// the detector remains completely local and always-on.
bool initialize();

// Activates one remote-ASR session. The ready tone is emitted only after the
// laptop returns a protocol acknowledgement within the acoustic guard window.
bool activate(uint32_t uid, uint32_t event_ms, uint32_t sample_rate);
bool begin(uint32_t uid, uint32_t event_ms, uint32_t sample_rate);
bool audio(uint32_t uid, uint32_t sequence, uint32_t event_ms,
           const int16_t* pcm, size_t samples);
bool end(uint32_t uid, uint32_t event_ms, uint32_t total_samples,
         uint32_t trim_samples, uint32_t whole_crc32);

#if CRESCENDO_CANARY
// Measurement only: timestamps use the device monotonic clock.
void canary_decision(uint32_t uid, int64_t decision_us);
#endif
bool endpoint_ready();
void service();
void shutdown();

}  // namespace crescendo::wifi_transport
