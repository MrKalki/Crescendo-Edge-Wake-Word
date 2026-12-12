#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <inttypes.h>

#include "driver/gpio.h"
#include "driver/i2s_std.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_ipc.h"
#include "esp_log.h"
#include "esp_rom_crc.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "freertos/idf_additions.h"
#include "sdkconfig.h"

#include "crescendo/crescendo_frontend.h"
#include "crescendo/int8_candidate_model.h"
#include "crescendo/resource_budget.h"
#include "crescendo/streaming_core.h"
#include "wifi_audio_transport.h"
#if CRESCENDO_CANARY
#include "lossless_audio_queue.h"
#if !CONFIG_FREERTOS_GENERATE_RUN_TIME_STATS || !CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
#error "Canary requires runtime statistics and diagnostic telemetry"
#endif
#endif

namespace {

extern "C" {
extern char _data_start[], _heap_low_start[];
extern char _iram_start[], _iram_end[];
extern char _rtc_fast_start[], _rtc_force_fast_end[];
extern char _rtc_data_start[], _rtc_force_slow_end[];
extern char _rtc_reserved_start[], _rtc_reserved_end[];
#if CONFIG_SPIRAM_ALLOW_BSS_SEG_EXTERNAL_MEMORY
extern char _ext_ram_bss_start[], _ext_ram_bss_end[];
#endif
#if CONFIG_SPIRAM_ALLOW_NOINIT_SEG_EXTERNAL_MEMORY
extern char _ext_ram_noinit_start[], _ext_ram_noinit_end[];
#endif
}

constexpr const char* kTag = "CRESCENDO";
constexpr uint32_t kI2sWarmupBlocks = 20;          // 1.00 s
constexpr size_t kInputHealthWindowBlocks = 20;    // rolling 1.00 s
constexpr uint32_t kUnhealthyBlocksPerWindow = 4;
constexpr uint32_t kMaximumAutomaticInputRecoveries = 3;
constexpr int64_t kInputRecoveryCooldownUs = 2000000;  // 2.00 s
constexpr uint32_t kInputQualificationCleanBlocks = 10;  // 0.50 s
constexpr float kQualificationMaximumBlockDc = 0.10f;
constexpr float kQualificationMaximumBlockAcRms = 0.08f;
constexpr float kSoftDcDriftWarning = 0.20f;
constexpr float kMaximumHardFaultBlockDc = 0.50f;
constexpr float kMaximumHealthyBlockAcRms = 0.45f;
constexpr size_t kMaximumNearRailSamples = 16;     // 2% of one block
constexpr size_t kMaximumZeroSamples = 792;        // 99% of one block
// A punctured I2S block can contain hundreds of valid-looking samples between
// repeated digital zero gaps. Count contiguous zeros, not only total zeros.
constexpr uint32_t kMaximumConsecutiveZeroSamples = 31;  // fail at 2 ms

struct AudioBlock {
    std::array<int16_t, crescendo::kAudioBlockSamples> pcm{};
    uint64_t sequence = 0;
};
static_assert(sizeof(AudioBlock) ==
                  crescendo::resource_budget::kAudioQueueItemBytes,
              "audio queue budget must match the queued block layout");

#if CRESCENDO_CANARY
struct QueuedAudio {
    uint64_t sequence;
    int64_t read_end_us;
    uint32_t crc;
    crescendo::queue_codec::Plan encoding;
    uint8_t* payload() { return reinterpret_cast<uint8_t*>(this + 1); }
};
#else
using QueuedAudio = AudioBlock;
#endif

struct InputHealth {
    float dc = 0.0f;
    float ac_rms = 0.0f;
    uint32_t near_rail = 0;
    uint32_t zeros = 0;
    uint32_t longest_zero_run = 0;
};

struct InputHealthWindow {
    std::array<uint8_t, kInputHealthWindowBlocks> invalid{};
    size_t cursor = 0;
    size_t filled = 0;
    uint32_t invalid_count = 0;

    void reset() {
        invalid.fill(0);
        cursor = 0;
        filled = 0;
        invalid_count = 0;
    }

    bool observe(bool healthy) {
        if (filled == invalid.size()) {
            invalid_count -= invalid[cursor];
        } else {
            ++filled;
        }
        const uint8_t value = healthy ? 0 : 1;
        invalid[cursor] = value;
        invalid_count += value;
        cursor = (cursor + 1) % invalid.size();
        // Never recover from a partial window. New I2S channels naturally
        // contain a few unstable startup blocks; judging three of them caused
        // the RT3.1 restart storm before warmup could finish.
        return filled == invalid.size() &&
            invalid_count >= kUnhealthyBlocksPerWindow;
    }
};

InputHealth measure_input_health(const AudioBlock& block) {
    double sum = 0.0;
    double sum_squares = 0.0;
    InputHealth health{};
    uint32_t zero_run = 0;
    for (const int16_t sample : block.pcm) {
        const double value = static_cast<double>(sample) / 32768.0;
        sum += value;
        sum_squares += value * value;
        const int32_t magnitude = std::abs(static_cast<int32_t>(sample));
        if (magnitude >= 32700) ++health.near_rail;
        if (sample == 0) {
            ++health.zeros;
            health.longest_zero_run = std::max(
                health.longest_zero_run, ++zero_run);
        } else {
            zero_run = 0;
        }
    }
    health.dc = static_cast<float>(sum / block.pcm.size());
    const double variance = std::max(
        0.0, sum_squares / block.pcm.size() -
            static_cast<double>(health.dc) * health.dc);
    health.ac_rms = static_cast<float>(std::sqrt(variance + 1.0e-12));
    return health;
}

bool input_hard_health_valid(const InputHealth& health) {
    return std::fabs(health.dc) < kMaximumHardFaultBlockDc &&
        health.ac_rms < kMaximumHealthyBlockAcRms &&
        health.near_rail <= kMaximumNearRailSamples &&
        health.zeros <= kMaximumZeroSamples &&
        health.longest_zero_run <= kMaximumConsecutiveZeroSamples;
}

bool input_qualification_valid(const InputHealth& health) {
    return input_hard_health_valid(health) &&
        std::fabs(health.dc) <= kQualificationMaximumBlockDc &&
        health.ac_rms <= kQualificationMaximumBlockAcRms;
}

uint32_t update_command_crc32(uint32_t crc, const uint8_t* data, size_t size) {
    // ESP32-S3 exposes the same reflected IEEE CRC32 implementation in ROM.
    // Keep the existing incremental API/CRC values while removing a private
    // 256-entry lookup table and its initialization/code footprint.
    return esp_rom_crc32_le(crc, data, static_cast<uint32_t>(size));
}

std::atomic<uint32_t> g_command_transport_drops{0};
TaskHandle_t g_command_transport_task_handle = nullptr;
std::atomic<uint32_t> g_audio_produced_sequence{0};
std::atomic<uint32_t> g_command_boundary_epoch{0};
std::atomic<bool> g_discard_for_command_boundary{false};
std::atomic<uint32_t> g_asr_ready_uid{0};
SemaphoreHandle_t g_transport_mutex = nullptr;

#if CONFIG_FREERTOS_GENERATE_RUN_TIME_STATS
struct WholeChipCpuSnapshot {
    uint64_t idle_us = 0;
    int64_t wall_us = 0;
};

void read_idle_counter_on_current_core(void* opaque) {
    auto* sample = static_cast<WholeChipCpuSnapshot*>(opaque);
    sample->idle_us = static_cast<uint64_t>(
        ulTaskGetIdleRunTimeCounterForCore(xPortGetCoreID()));
    sample->wall_us = esp_timer_get_time();
}

bool sample_whole_chip_idle(WholeChipCpuSnapshot (&out)[2]) {
    // detector_task is pinned to Core 1. Read Core 0 through IDF's IPC task so
    // its idle residency is committed before the counter is sampled, then read
    // the local Core 1 counter. The callback is tiny and runs only once/second.
    if (xPortGetCoreID() != 1) return false;
    if (esp_ipc_call_blocking(0, &read_idle_counter_on_current_core, &out[0]) != ESP_OK) {
        return false;
    }
    read_idle_counter_on_current_core(&out[1]);
    return true;
}

bool cpu_busy_pct(const WholeChipCpuSnapshot& previous,
                  const WholeChipCpuSnapshot& current,
                  double& busy_pct) {
    if (current.wall_us <= previous.wall_us || current.idle_us < previous.idle_us) {
        return false;
    }
    const uint64_t wall = static_cast<uint64_t>(current.wall_us - previous.wall_us);
    const uint64_t idle = current.idle_us - previous.idle_us;
    if (wall == 0 || (idle > wall && idle - wall > 1000)) return false;
    const uint64_t bounded_idle = std::min(idle, wall);
    busy_pct = 100.0 * (1.0 - static_cast<double>(bounded_idle) /
                                 static_cast<double>(wall));
    return busy_pct >= 0.0 && busy_pct <= 100.0;
}
#endif

struct TransportGuard {
    bool locked = false;
    TransportGuard() {
        locked = g_transport_mutex && xSemaphoreTake(g_transport_mutex, portMAX_DELAY) == pdTRUE;
    }
    ~TransportGuard() { if (locked) xSemaphoreGive(g_transport_mutex); }
};

void clear_audio_queue();
void log_ram_snapshot(const char* label);

bool activate_remote_asr(uint32_t uid) {
    // From this point until the ready tone ends, new microphone blocks are
    // intentionally discarded. The user-facing contract starts after beep.
    g_discard_for_command_boundary.store(true, std::memory_order_release);
    const uint32_t event_ms = static_cast<uint32_t>(esp_timer_get_time() / 1000);
    bool ready = false;
    {
        TransportGuard guard;
        ready = guard.locked && crescendo::wifi_transport::activate(
            uid, event_ms, crescendo::kSampleRate);
    }
    clear_audio_queue();
    g_command_boundary_epoch.fetch_add(1, std::memory_order_release);
    g_asr_ready_uid.store(ready ? uid : 0, std::memory_order_release);
    g_discard_for_command_boundary.store(false, std::memory_order_release);
    if (!ready) {
        g_command_transport_drops.fetch_add(1, std::memory_order_relaxed);
        ESP_LOGE(kTag, "ASR_SESSION_ACTIVATION_FAILED uid=%" PRIu32, uid);
    }
    return ready;
}

struct EspCommandSink {
    uint32_t samples = 0;
    uint32_t uid = 0;
    uint32_t block_sequence = 0;
    uint32_t crc32 = 0;

    static bool begin(void* opaque, uint32_t uid, int sample_rate) {
        auto& self = *static_cast<EspCommandSink*>(opaque);
        self.samples = 0; self.uid = uid; self.block_sequence = 0; self.crc32 = 0;
        if (g_asr_ready_uid.load(std::memory_order_acquire) != uid) return false;
        TransportGuard guard;
        const bool ok = guard.locked && crescendo::wifi_transport::begin(
            uid, static_cast<uint32_t>(esp_timer_get_time() / 1000),
            static_cast<uint32_t>(sample_rate));
        if (!ok) g_command_transport_drops.fetch_add(1, std::memory_order_relaxed);
#if CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
        if (ok) ESP_LOGI(kTag, "COMMAND_STREAM_BEGIN uid=%" PRIu32 " rate=%d", uid, sample_rate);
#endif
        return ok;
    }

    static bool write(void* opaque, const int16_t* pcm, size_t count) {
        auto& self = *static_cast<EspCommandSink*>(opaque);
        if (!pcm || count == 0) return true;
        size_t offset = 0;
        while (offset < count) {
            const size_t take = std::min(static_cast<size_t>(crescendo::kAudioBlockSamples), count - offset);
            const uint32_t seq = self.block_sequence++;
            const uint32_t event_ms = static_cast<uint32_t>(esp_timer_get_time() / 1000);
            const size_t bytes = take * sizeof(int16_t);
            bool sent = false;
            {
                TransportGuard guard;
                sent = guard.locked && crescendo::wifi_transport::audio(
                    self.uid, seq, event_ms, pcm + offset, take);
            }
            if (!sent) {
                g_command_transport_drops.fetch_add(1, std::memory_order_relaxed);
                ESP_LOGE(kTag, "COMMAND_TRANSPORT_SEND_FAILED uid=%" PRIu32 " block=%" PRIu32, self.uid, seq);
                return false;
            }
            self.crc32 = update_command_crc32(self.crc32,
                reinterpret_cast<const uint8_t*>(pcm + offset), bytes);
            self.samples += static_cast<uint32_t>(take);
            offset += take;
        }
        return true;
    }

    static void end(void* opaque, uint32_t uid, uint32_t trim,
                    crescendo::CommandEndReason reason) {
        auto& self = *static_cast<EspCommandSink*>(opaque);
        const uint32_t useful = trim < self.samples ? self.samples - trim : 0;
        bool ok = false;
        {
            TransportGuard guard;
            ok = guard.locked && crescendo::wifi_transport::end(
                uid, static_cast<uint32_t>(esp_timer_get_time() / 1000),
                self.samples, trim, self.crc32);
        }
        if (!ok) g_command_transport_drops.fetch_add(1, std::memory_order_relaxed);
        g_asr_ready_uid.store(0, std::memory_order_release);
#if CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
        ESP_LOGW(kTag, "COMMAND_READY uid=%" PRIu32 " samples=%" PRIu32
                 " duration_ms=%" PRIu32 " reason=%s end_sent=%d",
                 uid, useful, useful * 1000 / crescendo::kSampleRate,
                 crescendo::command_end_reason_name(reason), ok ? 1 : 0);
#else
        (void)uid; (void)useful; (void)reason;
#endif
    }
};

constexpr uint32_t kCandidateMagic = 0x43523633u;  // "CR63"
#if defined(CRESCENDO_PAIRED_CAPTURE) && CRESCENDO_PAIRED_CAPTURE
constexpr uint16_t kCandidateFormatVersion = 3;
#else
constexpr uint16_t kCandidateFormatVersion = 2;
#endif
constexpr size_t kCandidateHeaderBytes = 256;
#if defined(CRESCENDO_PAIRED_CAPTURE) && CRESCENDO_PAIRED_CAPTURE
// 1.50 s raw plus a possible 1.50 s fallback model window is 96,000 bytes.
constexpr size_t kCandidateSlotBytes = 0x18000;  // 98,304 bytes, sector aligned
#else
constexpr size_t kCandidateSlotBytes = 0x16000;  // legacy v2 slot geometry
#endif

struct CandidateHeader {
    uint32_t magic;
    uint16_t version;
    uint16_t header_bytes;
    uint32_t sequence;
    uint32_t utterance_id;
    uint32_t sample_rate;
    uint32_t samples;
    uint8_t decision;
    uint8_t decision_path;
    uint16_t reserved0;
    float score;
    float margin;
    float global_score;
    float temporal_score;
    float phonetic_score;
    float joint_score;
    float multiview_score;
    float pclr_median;
    uint32_t frames;
    uint32_t saturated_values;
    float state_margins[5];
    uint32_t audio_crc32;
    uint32_t model_input_hash_before;
    uint32_t model_input_hash_after;
    uint8_t reserved[156];
};
static_assert(sizeof(CandidateHeader) == kCandidateHeaderBytes,
              "candidate flash header must stay stable");

uint32_t update_crc32(uint32_t crc, const uint8_t* data, size_t size) {
    return esp_rom_crc32_le(crc, data, static_cast<uint32_t>(size));
}

struct EspCandidateStore {
    const esp_partition_t* partition = nullptr;
    uint32_t slot_count = 0;
    uint32_t next_slot = 0;
    uint32_t next_sequence = 1;
    uint32_t active_slot = 0;
    uint32_t active_sequence = 0;
    uint32_t active_uid = 0;
    uint32_t expected_samples = 0;
    uint32_t written_samples = 0;
    uint32_t crc32 = 0;
    int64_t persistence_started_us = 0;
    bool active = false;
    uint32_t pre_erased_slot = 0;
    bool pre_erased_ready = false;

    bool init() {
        partition = esp_partition_find_first(
            ESP_PARTITION_TYPE_DATA,
            static_cast<esp_partition_subtype_t>(0x82), "storage");
        if (!partition || partition->size < kCandidateSlotBytes) return false;
        slot_count = static_cast<uint32_t>(partition->size / kCandidateSlotBytes);
        uint32_t maximum_sequence = 0;
        uint32_t maximum_slot = 0;
        for (uint32_t slot = 0; slot < slot_count; ++slot) {
            CandidateHeader header{};
            if (esp_partition_read(partition, slot * kCandidateSlotBytes,
                                   &header, sizeof(header)) != ESP_OK) {
                continue;
            }
            if (header.magic == kCandidateMagic &&
                header.version == kCandidateFormatVersion &&
                header.header_bytes == kCandidateHeaderBytes &&
                header.sequence >= maximum_sequence) {
                maximum_sequence = header.sequence;
                maximum_slot = slot;
            }
        }
        next_sequence = maximum_sequence + 1;
        next_slot = maximum_sequence == 0 ? 0 : (maximum_slot + 1) % slot_count;
        // Pay the first slot erase once at boot, not after VERIFYING. Every
        // subsequent slot is prepared after the preceding verdict.
        pre_erased_slot = next_slot;
        pre_erased_ready = esp_partition_erase_range(
            partition, pre_erased_slot * kCandidateSlotBytes,
            kCandidateSlotBytes) == ESP_OK;
#if CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
        ESP_LOGI(kTag,
                 "CANDIDATE_STORE_READY slots=%" PRIu32
                 " next_slot=%" PRIu32 " next_sequence=%" PRIu32,
                 slot_count, next_slot, next_sequence);
#endif
        return true;
    }

    static bool begin(void* opaque, uint32_t uid, int, uint32_t samples) {
        auto& self = *static_cast<EspCandidateStore*>(opaque);
        if (!self.partition || samples * sizeof(int16_t) + kCandidateHeaderBytes >
                kCandidateSlotBytes) {
            return false;
        }
        self.active_slot = self.next_slot;
        self.active_sequence = self.next_sequence;
        self.active_uid = uid;
        self.expected_samples = samples;
        self.written_samples = 0;
        self.crc32 = 0;
        self.persistence_started_us = esp_timer_get_time();
        self.active = self.pre_erased_ready &&
            self.pre_erased_slot == self.active_slot;
        self.pre_erased_ready = false;
        if (!self.active) {
            self.active = esp_partition_erase_range(
                self.partition, self.active_slot * kCandidateSlotBytes,
                kCandidateSlotBytes) == ESP_OK;
        }
        return self.active;
    }

    static bool write(void* opaque, const int16_t* pcm, size_t samples) {
        auto& self = *static_cast<EspCandidateStore*>(opaque);
        if (!self.active || !pcm || self.written_samples + samples >
                self.expected_samples) {
            self.active = false;
            return false;
        }
        const size_t bytes = samples * sizeof(int16_t);
        const size_t offset = self.active_slot * kCandidateSlotBytes +
            kCandidateHeaderBytes + self.written_samples * sizeof(int16_t);
        if (esp_partition_write(self.partition, offset, pcm, bytes) != ESP_OK) {
            self.active = false;
            return false;
        }
        self.crc32 = update_crc32(
            self.crc32, reinterpret_cast<const uint8_t*>(pcm), bytes);
        self.written_samples += static_cast<uint32_t>(samples);
        return true;
    }

    static void finish(void* opaque, const crescendo::CoreEvent& event) {
        auto& self = *static_cast<EspCandidateStore*>(opaque);
        if (!self.active || self.written_samples != self.expected_samples) {
            ESP_LOGE(kTag, "CANDIDATE_STORE_FAILED uid=%" PRIu32, event.utterance_id);
            self.active = false;
            return;
        }
        CandidateHeader header{};
        header.magic = kCandidateMagic;
        header.version = kCandidateFormatVersion;
        header.header_bytes = kCandidateHeaderBytes;
        header.sequence = self.active_sequence;
        header.utterance_id = event.utterance_id;
        header.sample_rate = crescendo::kSampleRate;
        header.samples = self.written_samples;
        header.decision = event.type == crescendo::EventType::Wake ? 1 : 0;
        header.decision_path = event.original_wake ? 1 :
            (event.multiview_wake ? 2 : 0);
        header.score = event.v615_student_score;
        header.margin = event.v615_student_margin;
        header.global_score = event.global_score;
        header.temporal_score = event.temporal_score;
        header.phonetic_score = event.phonetic_score;
        header.joint_score = event.joint_score;
        header.multiview_score = event.multiview_score;
        header.pclr_median = event.pclr_median;
        header.frames = static_cast<uint32_t>(event.total_state_frames);
        header.saturated_values = event.saturated_values;
        std::copy(event.margins.begin(), event.margins.end(), header.state_margins);
        header.audio_crc32 = self.crc32;
        header.model_input_hash_before = event.model_input_hash_before;
        header.model_input_hash_after = event.model_input_hash_after;
#if defined(CRESCENDO_PAIRED_CAPTURE) && CRESCENDO_PAIRED_CAPTURE
        // v3 payload layout: sealed raw PCM16 followed immediately by the
        // exact selected model PCM16. The first 20 reserved bytes encode the
        // geometry; all existing v2 header offsets remain unchanged.
        const uint32_t geometry[5] = {
            event.raw_candidate_samples,
            event.candidate_samples,
            event.model_head_trimmed_samples,
            event.model_tail_trimmed_samples,
            static_cast<uint32_t>(
                event.candidate_trigger_sample - event.candidate_start_sample),
        };
        std::memcpy(header.reserved, geometry, sizeof(geometry));
#endif
        const size_t offset = self.active_slot * kCandidateSlotBytes;
        if (esp_partition_write(self.partition, offset, &header, sizeof(header)) != ESP_OK) {
            ESP_LOGE(kTag, "CANDIDATE_HEADER_FAILED uid=%" PRIu32, event.utterance_id);
            self.active = false;
            return;
        }
#if CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
        ESP_LOGI(kTag,
                 "CANDIDATE_SAVED sequence=%" PRIu32 " slot=%" PRIu32
                 " uid=%" PRIu32 " samples=%" PRIu32 " crc32=%08" PRIx32,
                 header.sequence, self.active_slot, event.utterance_id,
                 header.samples, header.audio_crc32);
        ESP_LOGI(kTag,
                 "MODEL_INPUT_AUDIT uid=%" PRIu32 " before=%08" PRIx32
                 " after=%08" PRIx32 " stable=%d",
                 event.utterance_id, header.model_input_hash_before,
                 header.model_input_hash_after,
                 event.model_input_stable ? 1 : 0);
#endif
        self.next_slot = (self.active_slot + 1) % self.slot_count;
        self.next_sequence = self.active_sequence + 1;
        self.active = false;
        self.pre_erased_slot = self.next_slot;
        self.pre_erased_ready = esp_partition_erase_range(
            self.partition, self.pre_erased_slot * kCandidateSlotBytes,
            kCandidateSlotBytes) == ESP_OK;
#if CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
        if (!self.pre_erased_ready) {
            ESP_LOGW(kTag, "next candidate slot pre-erase failed");
        }
        ESP_LOGI(kTag, "METRIC_PERSIST_US=%" PRId64,
                 self.persistence_started_us > 0
                     ? esp_timer_get_time() - self.persistence_started_us : -1);
#endif
    }
};

void command_transport_task(void*) {
    bool initialized = false;
    { TransportGuard guard; initialized = guard.locked && crescendo::wifi_transport::initialize(); }
    if (!initialized) {
        ESP_LOGE(kTag, "WIFI_TRANSPORT_INIT_FAILED");
    }
    log_ram_snapshot("post_wifi_init");
    ESP_LOGI(kTag,
             "TASK_READY name=transport_preconnect core=%d priority=5"
             " protocol=binary_tcp_v1 host=%s port=%d",
             xPortGetCoreID(), CONFIG_CRESCENDO_ASR_HOST,
             CONFIG_CRESCENDO_ASR_PORT);

#if defined(CRESCENDO_APPLIANCE250K) && CRESCENDO_APPLIANCE250K
    // CRESCENDO is a single-purpose appliance. The only permanent job this
    // task previously performed after boot was a 100 ms reconnect poll. Once
    // the persistent TCP endpoint is established, keep the socket but release
    // the temporary worker stack/TCB. If Wi-Fi later reconnects, activate() already
    // performs the same guarded lazy connect + retry before the ready tone.
    constexpr uint32_t kPreconnectAttempts = 100;  // 10 s maximum boot assist.
    for (uint32_t attempt = 0;
         initialized && attempt < kPreconnectAttempts &&
         !crescendo::wifi_transport::endpoint_ready(); ++attempt) {
        { TransportGuard guard; if (guard.locked) crescendo::wifi_transport::service(); }
        if (!crescendo::wifi_transport::endpoint_ready()) {
            vTaskDelay(pdMS_TO_TICKS(100));
        }
    }
    const bool preconnected = crescendo::wifi_transport::endpoint_ready();
    ESP_LOGI(kTag,
             "TRANSPORT_PRECONNECT_WORKER_EXIT endpoint_ready=%d stack_released=%u",
             preconnected ? 1 : 0,
             static_cast<unsigned>(crescendo::resource_budget::kCommandTransportTaskStackBytes));
    vTaskDelete(nullptr);
#else
    while (true) {
        { TransportGuard guard; if (guard.locked) crescendo::wifi_transport::service(); }
        vTaskDelay(pdMS_TO_TICKS(100));
    }
#endif
}


crescendo::StreamingCore* g_core = nullptr;
EspCommandSink g_command_sink;
QueueHandle_t g_audio_queue = nullptr;
StaticQueue_t g_audio_queue_state{};
std::array<uint8_t, crescendo::resource_budget::kAudioQueueBlocks * sizeof(AudioBlock*)>
    g_audio_queue_storage{};
i2s_chan_handle_t g_rx = nullptr;
int64_t g_verify_started_us = 0;
#if CRESCENDO_CANARY
std::atomic<uint32_t> g_ram_observed_peak{0}, g_verify_ram_peak{0};
std::atomic<uint32_t> g_codec_checked{0}, g_codec_errors{0};
std::atomic<uint32_t> g_codec_raw_blocks{0}, g_codec_compressed_blocks{0};
std::atomic<uint32_t> g_codec_payload_bytes{0}, g_codec_encode_max_us{0};
std::atomic<bool> g_canary_verifying{false};
uint32_t g_activity_generation = 0;
bool g_idle_listening = false;
int64_t g_processing_read_end_us = 0;
WholeChipCpuSnapshot g_verify_cpu_start[2]{};
bool g_verify_cpu_valid = false;
void atomic_max(std::atomic<uint32_t>& value, uint32_t next) {
    uint32_t prior=value.load(std::memory_order_relaxed);
    while (prior < next && !value.compare_exchange_weak(prior,next,std::memory_order_relaxed)) {}
}
#endif
std::atomic<uint32_t> g_verification_generation{0};
std::atomic<uint32_t> g_dropped_audio_blocks{0};
std::atomic<bool> g_verification_active{false};
std::atomic<uint32_t> g_verification_mode{0};  // 0 none, 1 prefix, 2 final
std::atomic<uint32_t> g_verification_intentional_discards{0};
std::atomic<uint32_t> g_audio_resync_epoch{0};
std::atomic<uint32_t> g_verification_buffered_blocks{0};
std::atomic<uint32_t> g_input_recovery_epoch{0};
std::atomic<uint32_t> g_input_recoveries{0};       // lifetime telemetry
std::atomic<uint32_t> g_input_recovery_attempts{0};
std::atomic<uint32_t> g_audio_queue_high_water{0};
TaskHandle_t g_audio_task_handle = nullptr;
TaskHandle_t g_detector_task_handle = nullptr;
esp_timer_handle_t g_feedback_timer = nullptr;
size_t g_internal_free_baseline = 0;
size_t g_psram_free_baseline = 0;

void clear_audio_queue() {
    if (!g_audio_queue) return;
    QueuedAudio* queued = nullptr;
    while (xQueueReceive(g_audio_queue, &queued, 0) == pdTRUE) {
        if (queued) heap_caps_free(queued);
        queued = nullptr;
    }
}

size_t linker_span(const char* begin, const char* end) {
    const uintptr_t lo = reinterpret_cast<uintptr_t>(begin);
    const uintptr_t hi = reinterpret_cast<uintptr_t>(end);
    return hi >= lo ? static_cast<size_t>(hi - lo) : 0;
}

size_t linked_static_ram_bytes() {
    size_t total = linker_span(_data_start, _heap_low_start) +
                   linker_span(_iram_start, _iram_end) +
                   linker_span(_rtc_fast_start, _rtc_force_fast_end) +
                   linker_span(_rtc_data_start, _rtc_force_slow_end) +
                   linker_span(_rtc_reserved_start, _rtc_reserved_end);
#if CONFIG_SPIRAM_ALLOW_BSS_SEG_EXTERNAL_MEMORY
    total += linker_span(_ext_ram_bss_start, _ext_ram_bss_end);
#endif
#if CONFIG_SPIRAM_ALLOW_NOINIT_SEG_EXTERNAL_MEMORY
    total += linker_span(_ext_ram_noinit_start, _ext_ram_noinit_end);
#endif
    return total;
}

#if CRESCENDO_CANARY
uint32_t sample_canary_ram() {
    const uint32_t current = static_cast<uint32_t>(linked_static_ram_bytes() +
        heap_caps_get_total_size(MALLOC_CAP_INTERNAL) - heap_caps_get_free_size(MALLOC_CAP_INTERNAL) +
        heap_caps_get_total_size(MALLOC_CAP_SPIRAM) - heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    atomic_max(g_ram_observed_peak,current);
    if (g_canary_verifying.load(std::memory_order_relaxed)) atomic_max(g_verify_ram_peak,current);
    return current;
}
void finish_canary_verification(const crescendo::CoreEvent& event) {
    const int64_t decided = esp_timer_get_time();
    WholeChipCpuSnapshot end[2]{};
    double c0 = -1, c1 = -1;
    const bool valid = sample_whole_chip_idle(end) && g_verify_cpu_valid &&
        cpu_busy_pct(g_verify_cpu_start[0],end[0],c0) &&
        cpu_busy_pct(g_verify_cpu_start[1],end[1],c1);
    sample_canary_ram();
    g_canary_verifying.store(false,std::memory_order_relaxed);
    int64_t word_end_to_decision = -1;
    if (event.type == crescendo::EventType::Wake && event.wake_end_frame >= 0 &&
        event.absolute_sample >= event.wake_end_sample && g_processing_read_end_us > 0) {
        const int64_t word_end_est = g_processing_read_end_us -
            static_cast<int64_t>((event.absolute_sample-event.wake_end_sample)*1000000ULL/crescendo::kSampleRate);
        word_end_to_decision = decided - word_end_est;
    }
    if (event.type == crescendo::EventType::Wake)
        crescendo::wifi_transport::canary_decision(event.utterance_id,decided);
    ESP_LOGI(kTag,"CANARY_VERIFY uid=%" PRIu32 " accepted=%d verify_us=%" PRId64
             " frontend_us=%" PRIu32 " fusion_us=%" PRIu32
             " cpu_valid=%d core0_pct=%.3f core1_pct=%.3f"
             " ram_observed_peak_bytes=%" PRIu32 " word_end_to_decision_est_us=%" PRId64,
             event.utterance_id,event.type==crescendo::EventType::Wake,
             decided-g_verify_started_us,event.frontend_us,event.original_fusion_us,
             valid?1:0,valid?c0:-1.0,valid?c1:-1.0,
             g_verify_ram_peak.load(),word_end_to_decision);
}
#endif

void log_ram_snapshot(const char* label) {
#if CRESCENDO_CANARY
    {
    const uint32_t current = sample_canary_ram();
    ESP_LOGI(kTag,"CANARY_RAM label=%s current_bytes=%" PRIu32 " observed_peak_bytes=%" PRIu32,
             label,current,g_ram_observed_peak.load());
    return;
    }
#endif
    const size_t internal_total = heap_caps_get_total_size(MALLOC_CAP_INTERNAL);
    const size_t internal_free = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    const size_t internal_min = heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL);
    const size_t psram_total = heap_caps_get_total_size(MALLOC_CAP_SPIRAM);
    const size_t psram_free = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    const size_t psram_min = heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM);
    const size_t stat = linked_static_ram_bytes();
    const size_t current = stat + (internal_total - internal_free) + (psram_total - psram_free);
    const size_t conservative = stat + (internal_total - internal_min) + (psram_total - psram_min);
    ESP_LOGW(kTag,
             "RAM_SNAPSHOT label=%s STATIC=%u INTERNAL_HEAP_USED=%u"
             " PSRAM_USED=%u TOTAL_CURRENT=%u TOTAL_CONSERVATIVE_PEAK=%u",
             label ? label : "unknown", static_cast<unsigned>(stat),
             static_cast<unsigned>(internal_total - internal_free),
             static_cast<unsigned>(psram_total - psram_free),
             static_cast<unsigned>(current), static_cast<unsigned>(conservative));
}

void feedback_off(void*) {
#if CONFIG_CRESCENDO_WAKE_GPIO >= 0
    gpio_set_level(static_cast<gpio_num_t>(CONFIG_CRESCENDO_WAKE_GPIO), 0);
#endif
}

void pulse_feedback() {
#if CONFIG_CRESCENDO_WAKE_GPIO >= 0
    gpio_set_level(static_cast<gpio_num_t>(CONFIG_CRESCENDO_WAKE_GPIO), 1);
    if (g_feedback_timer) {
        if (esp_timer_is_active(g_feedback_timer)) {
            (void)esp_timer_stop(g_feedback_timer);
        }
        (void)esp_timer_start_once(g_feedback_timer, 140000);
    }
#endif
}

void on_event(void*, const crescendo::CoreEvent& event) {
#if CRESCENDO_CANARY
    if (event.type != crescendo::EventType::MemoryStage) ++g_activity_generation;
    if (event.type == crescendo::EventType::CalibrationComplete || event.type == crescendo::EventType::Rearmed)
        g_idle_listening = true;
    if (event.type == crescendo::EventType::Claim || event.type == crescendo::EventType::Verify ||
        event.type == crescendo::EventType::CommandArmed || event.type == crescendo::EventType::Calibrating)
        g_idle_listening = false;
    if (event.type == crescendo::EventType::Wake || event.type == crescendo::EventType::Reject)
        finish_canary_verification(event);
#endif
    switch (event.type) {
        case crescendo::EventType::Calibrating:
            if (event.calibration_seconds == 0) {
                ESP_LOGI(kTag, "CALIBRATING BACKGROUND (5 seconds) - stay quiet...");
            } else {
                ESP_LOGI(kTag, "CALIBRATING %" PRIu32 "/5",
                         event.calibration_seconds);
            }
            break;
        case crescendo::EventType::CalibrationComplete:
            g_input_recovery_attempts.store(0, std::memory_order_relaxed);
            ESP_LOGI(kTag,
                     "CALIBRATION COMPLETE background=%.5f wake_gate=%.5f",
                     event.background_rms, event.activity_threshold);
            ESP_LOGI(kTag, "LISTENING...");
            log_ram_snapshot("idle_listening");
            break;
        case crescendo::EventType::Claim:
#if CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
            ESP_LOGI(kTag,
                     "CLAIM DETECTED [uid=%" PRIu32 "] fg=%.5f eos_raw=%.5f",
                     event.utterance_id, event.block_rms, event.silence_threshold);
#endif
            log_ram_snapshot("candidate_claimed");
            break;
        case crescendo::EventType::Verify: {
            log_ram_snapshot("pre_verify");
#if CRESCENDO_CANARY
            g_verify_cpu_valid = sample_whole_chip_idle(g_verify_cpu_start);
            g_verify_ram_peak.store(0,std::memory_order_relaxed);
            g_canary_verifying.store(true,std::memory_order_relaxed);
            sample_canary_ram();
#endif
            g_verify_started_us = esp_timer_get_time();
            g_verification_generation.fetch_add(1, std::memory_order_relaxed);
            const bool prefix_mode = event.message != nullptr &&
                std::strcmp(event.message, "ROLLING_PREFIX_JOINT_FUSION") == 0;
            g_verification_mode.store(prefix_mode ? 1u : 2u, std::memory_order_release);
            g_verification_active.store(true, std::memory_order_release);
            ESP_LOGI(kTag, "VERIFYING [uid=%" PRIu32 "] mode=%s...",
                     event.utterance_id,
                     event.message ? event.message : "INT8_JOINT_FUSION");
#if CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
            const bool prefix_probe = event.message != nullptr &&
                std::strcmp(event.message, "ROLLING_PREFIX_JOINT_FUSION") == 0;
            ESP_LOGI(kTag,
                     "%s uid=%" PRIu32
                     " reason=%s raw_samples=%" PRIu32
                     " model_samples=%" PRIu32
                     " raw_ms=%" PRIu32 " model_ms=%" PRIu32
                     " model_head_trim_ms=%" PRIu32
                     " model_tail_trim_ms=%" PRIu32
                     " trailing_ms=%" PRIu32
                     " canon_bg=%.5f canon_peak_fg=%.5f canon_gate=%.5f",
                     prefix_probe ? "PREFIX_SNAPSHOT" : "CANDIDATE_FINALIZED",
                     event.utterance_id,
                     event.candidate_end_reason != nullptr
                         ? event.candidate_end_reason : "unknown",
                     event.raw_candidate_samples,
                     event.candidate_samples,
                     event.raw_candidate_samples * 1000 / crescendo::kSampleRate,
                     event.candidate_samples * 1000 / crescendo::kSampleRate,
                     event.model_head_trimmed_samples * 1000 /
                         crescendo::kSampleRate,
                     event.model_tail_trimmed_samples * 1000 /
                         crescendo::kSampleRate,
                     event.candidate_trailing_samples * 1000 /
                         crescendo::kSampleRate,
                     event.canonical_background_rms,
                     event.canonical_peak_foreground,
                     event.canonical_activity_threshold);
#endif
            break;
        }
        case crescendo::EventType::MemoryStage:
            log_ram_snapshot(event.message ? event.message : "memory_stage");
            break;
        case crescendo::EventType::ProbeDeferred:
#if CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
            ESP_LOGI(kTag,
                     "PREFIX_DEFERRED uid=%" PRIu32
                     " score=%.6f joint=%.6f multiview=%.6f"
                     " action=continue_capture",
                     event.utterance_id, event.v615_student_score,
                     event.joint_score, event.multiview_score);
            ESP_LOGI(kTag,
                     "METRIC_FRONTEND_US=%" PRIu32
                     " METRIC_ORIGINAL_FUSION_US=%" PRIu32
                     " METRIC_MULTIVIEW_US=%" PRIu32,
                     event.frontend_us, event.original_fusion_us,
                     event.multiview_us);
            ESP_LOGI(kTag, "METRIC_PREFIX_VERIFY_US=%" PRId64,
                     g_verify_started_us > 0
                         ? esp_timer_get_time() - g_verify_started_us : -1);
#endif
            g_verification_active.store(false, std::memory_order_release);
            g_verification_mode.store(0, std::memory_order_release);
            break;
        case crescendo::EventType::Wake:
            ESP_LOGW(kTag, "ACCEPTED [uid=%" PRIu32 "] - WAKE",
                     event.utterance_id);
#if CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
            ESP_LOGI(kTag,
                     "WAKE_BOUNDARY uid=%" PRIu32 " frame=%" PRId32
                     " absolute_sample=%" PRIu64,
                     event.utterance_id, event.wake_end_frame,
                     event.wake_end_sample);
            ESP_LOGI(kTag,
                     "EVIDENCE path=%s score=%.6f margin=%.6f frames=%.0f"
                     " global=%.6f temporal=%.6f phonetic=%.6f"
                     " joint=%.6f multiview=%.6f pclr_median=%.6f sat=%" PRIu32,
                     event.original_wake ? "ORIGINAL" : "MULTIVIEW",
                     event.v615_student_score, event.v615_student_margin,
                     event.total_state_frames, event.global_score,
                     event.temporal_score, event.phonetic_score,
                     event.joint_score, event.multiview_score,
                     event.pclr_median, event.saturated_values);
            ESP_LOGI(kTag,
                     "METRIC_FRONTEND_US=%" PRIu32
                     " METRIC_ORIGINAL_FUSION_US=%" PRIu32
                     " METRIC_MULTIVIEW_US=%" PRIu32,
                     event.frontend_us, event.original_fusion_us,
                     event.multiview_us);
            ESP_LOGW(kTag, "METRIC_VERIFY_US=%" PRId64,
                     g_verify_started_us > 0
                         ? esp_timer_get_time() - g_verify_started_us : -1);
#endif
            g_verification_active.store(false, std::memory_order_release);
            g_verification_mode.store(0, std::memory_order_release);
            log_ram_snapshot("post_wake_verify");
            break;
        case crescendo::EventType::Reject:
            ESP_LOGI(kTag, "REJECTED [uid=%" PRIu32 "]",
                     event.utterance_id);
#if CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
            ESP_LOGI(kTag,
                     "EVIDENCE score=%.6f margin=%.6f frames=%.0f"
                     " global=%.6f temporal=%.6f phonetic=%.6f"
                     " joint=%.6f multiview=%.6f pclr_median=%.6f sat=%" PRIu32,
                     event.v615_student_score, event.v615_student_margin,
                     event.total_state_frames, event.global_score,
                     event.temporal_score, event.phonetic_score,
                     event.joint_score, event.multiview_score,
                     event.pclr_median, event.saturated_values);
            ESP_LOGI(kTag,
                     "METRIC_FRONTEND_US=%" PRIu32
                     " METRIC_ORIGINAL_FUSION_US=%" PRIu32
                     " METRIC_MULTIVIEW_US=%" PRIu32,
                     event.frontend_us, event.original_fusion_us,
                     event.multiview_us);
            ESP_LOGI(kTag, "METRIC_VERIFY_US=%" PRId64,
                     g_verify_started_us > 0
                         ? esp_timer_get_time() - g_verify_started_us : -1);
#endif
            g_verification_active.store(false, std::memory_order_release);
            g_verification_mode.store(0, std::memory_order_release);
#if CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
            ESP_LOGI(kTag,
                     "VERIFY_BACKLOG_PRESERVED blocks=%u audio_ms=%u",
                     static_cast<unsigned>(uxQueueMessagesWaiting(g_audio_queue)),
                     static_cast<unsigned>(uxQueueMessagesWaiting(g_audio_queue) * 50));
#endif
            log_ram_snapshot("post_reject_verify");
            break;
        case crescendo::EventType::CommandArmed:
            ESP_LOGW(kTag, "WAKE_LISTEN [uid=%" PRIu32 "]",
                     event.utterance_id);
            // The laptop endpoint is kept connected while idle. Each accepted
            // wake activates a fresh ASR session and the transport task emits
            // the short ready tone only after the laptop acknowledges it.
            (void)activate_remote_asr(event.utterance_id);
            pulse_feedback();
            break;
        case crescendo::EventType::CommandStarted:
#if CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
            ESP_LOGI(kTag,
                     "%s [uid=%" PRIu32 "] start_sample=%" PRIu64
                     " buffered_samples=%" PRIu32,
                     event.message ? event.message : "COMMAND_RECORDING",
                     event.utterance_id, event.absolute_sample,
                     event.command_samples);
#endif
            break;
        case crescendo::EventType::CommandEnded:
            log_ram_snapshot("post_command");
            ESP_LOGW(kTag,
                     "COMMAND_COMPLETE [uid=%" PRIu32 "] samples=%" PRIu32,
                     event.utterance_id,
                     event.command_samples - event.trim_trailing_samples);
            break;
        case crescendo::EventType::CommandTimeout:
            log_ram_snapshot("command_timeout");
            ESP_LOGI(kTag, "COMMAND_TIMEOUT [uid=%" PRIu32 "]",
                     event.utterance_id);
            break;
        case crescendo::EventType::Rearmed:
            ESP_LOGI(kTag, "LISTENING...");
            log_ram_snapshot("idle_rearmed");
            break;
        case crescendo::EventType::Error:
            ESP_LOGE(kTag,
                     "CORE_ERROR uid=%" PRIu32 " message=%s"
                     " background=%.5f wake_gate=%.5f",
                     event.utterance_id, event.message ? event.message : "",
                     event.background_rms, event.activity_threshold);
            if (event.message != nullptr &&
                std::strcmp(event.message, "UNHEALTHY_CALIBRATION_RETRY") == 0) {
                // Acoustic contamination extends calibration inside the
                // portable core.  It is not evidence of an electrical I2S
                // failure and must never recreate the channel.
                ESP_LOGW(kTag,
                         "CALIBRATION_EXTENDED reason=ACOUSTIC_BACKGROUND");
            }
            break;
        case crescendo::EventType::Listening:
            ESP_LOGI(kTag, "LISTENING...");
            break;
    }
}

esp_err_t create_i2s_input() {
    i2s_chan_config_t channel = I2S_CHANNEL_DEFAULT_CONFIG(
        I2S_NUM_AUTO, I2S_ROLE_MASTER);
    channel.dma_desc_num = crescendo::resource_budget::kI2sDmaDescriptors;
    channel.dma_frame_num = crescendo::resource_budget::kI2sDmaFrames;
    i2s_chan_handle_t input = nullptr;
    esp_err_t error = i2s_new_channel(&channel, nullptr, &input);
    if (error != ESP_OK) return error;

    i2s_std_config_t config = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(crescendo::kSampleRate),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(
            I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = static_cast<gpio_num_t>(CONFIG_CRESCENDO_I2S_BCLK_GPIO),
            .ws = static_cast<gpio_num_t>(CONFIG_CRESCENDO_I2S_WS_GPIO),
            .dout = I2S_GPIO_UNUSED,
            .din = static_cast<gpio_num_t>(CONFIG_CRESCENDO_I2S_DIN_GPIO),
            .invert_flags = {
                .mclk_inv = false,
                .bclk_inv = false,
                .ws_inv = false,
            },
        },
    };
#if CONFIG_CRESCENDO_MIC_RIGHT
    config.slot_cfg.slot_mask = I2S_STD_SLOT_RIGHT;
#else
    config.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;
#endif
    error = i2s_channel_init_std_mode(input, &config);
    if (error == ESP_OK) error = i2s_channel_enable(input);
    if (error != ESP_OK) {
        (void)i2s_channel_disable(input);
        (void)i2s_del_channel(input);
        return error;
    }
    g_rx = input;
    return ESP_OK;
}

void init_i2s() {
    ESP_ERROR_CHECK(create_i2s_input());
}

bool recreate_i2s_input() {
    i2s_chan_handle_t previous = g_rx;
    g_rx = nullptr;
    if (previous != nullptr) {
        (void)i2s_channel_disable(previous);
        (void)i2s_del_channel(previous);
    }
    vTaskDelay(pdMS_TO_TICKS(20));
    for (int attempt = 1; attempt <= 3; ++attempt) {
        const esp_err_t error = create_i2s_input();
        if (error == ESP_OK) return true;
        ESP_LOGE(kTag, "I2S recreate attempt=%d failed: %s",
                 attempt, esp_err_to_name(error));
        vTaskDelay(pdMS_TO_TICKS(50));
    }
    return false;
}

void audio_task(void*) {
    std::array<int32_t, crescendo::kAudioBlockSamples> raw{};
    AudioBlock block{};
    uint32_t warmup_remaining = kI2sWarmupBlocks;
    uint32_t qualification_clean_blocks = 0;
    uint32_t qualification_elapsed_blocks = 0;
    uint32_t consecutive_read_errors = 0;
    uint32_t healthy_blocks_after_fault = 0;
    uint32_t soft_dc_warning_cooldown = 0;
    uint64_t produced_sequence = 0;
    bool qualifying_input = false;
    bool input_fault_latched = false;
    int64_t last_recovery_us = -kInputRecoveryCooldownUs;
    InputHealthWindow health_window{};
    ESP_LOGI(kTag,
             "TASK_READY name=audio core=%d priority=%u queue_blocks=%u",
             xPortGetCoreID(), static_cast<unsigned>(uxTaskPriorityGet(nullptr)),
             static_cast<unsigned>(crescendo::resource_budget::kAudioQueueBlocks));
    auto recover_input = [&](const char* reason, bool forced) {
        const int64_t now = esp_timer_get_time();
        if (!forced && now - last_recovery_us < kInputRecoveryCooldownUs) {
            return false;
        }
        if (!forced &&
            g_input_recovery_attempts.load(std::memory_order_relaxed) >=
                kMaximumAutomaticInputRecoveries) {
            if (!input_fault_latched) {
                input_fault_latched = true;
                healthy_blocks_after_fault = 0;
                ESP_LOGE(kTag,
                         "INPUT_FAULT_LATCHED after %u recoveries; waiting for"
                         " one clean second",
                         static_cast<unsigned>(
                             kMaximumAutomaticInputRecoveries));
            }
            return false;
        }
        const uint32_t lifetime_recovery = g_input_recoveries.fetch_add(
            1, std::memory_order_relaxed) + 1;
        const uint32_t consecutive_recovery = g_input_recovery_attempts.fetch_add(
            1, std::memory_order_relaxed) + 1;
        last_recovery_us = now;
        ESP_LOGE(kTag,
                 "INPUT_RECOVERY_BEGIN lifetime=%" PRIu32
                 " consecutive=%" PRIu32
                 " reason=%s - recreating I2S and calibration",
                 lifetime_recovery, consecutive_recovery, reason);
        clear_audio_queue();
        const bool ready = recreate_i2s_input();
        health_window.reset();
        consecutive_read_errors = 0;
        warmup_remaining = kI2sWarmupBlocks;
        qualification_clean_blocks = 0;
        qualification_elapsed_blocks = 0;
        qualifying_input = false;
        if (ready) {
            ESP_LOGI(kTag, "I2S INPUT WARMUP (1 second) - stay quiet...");
        } else {
            ESP_LOGE(kTag,
                     "INPUT_FAULT I2S recreation failed; retrying safely");
        }
        return ready;
    };
    ESP_LOGI(kTag, "I2S INPUT WARMUP (1 second) - stay quiet...");
    while (true) {
        if (g_rx == nullptr) {
            (void)recover_input("I2S_UNAVAILABLE", true);
            if (g_rx == nullptr) vTaskDelay(pdMS_TO_TICKS(1000));
            continue;
        }
        size_t bytes_read = 0;
        const esp_err_t error = i2s_channel_read(
            g_rx, raw.data(), sizeof(raw), &bytes_read, portMAX_DELAY);
#if CRESCENDO_CANARY
        const int64_t read_end_us = esp_timer_get_time();
#endif
        if (error != ESP_OK) {
            ESP_LOGE(kTag, "I2S read failed: %s", esp_err_to_name(error));
            if (++consecutive_read_errors >= 3) {
                (void)recover_input("READ_FAILURE", false);
            } else {
                vTaskDelay(pdMS_TO_TICKS(20));
            }
            continue;
        }
        consecutive_read_errors = 0;
        const size_t count = bytes_read / sizeof(int32_t);
        if (count != crescendo::kAudioBlockSamples) continue;
        block.sequence = ++produced_sequence;
        g_audio_produced_sequence.store(
            static_cast<uint32_t>(produced_sequence), std::memory_order_release);
        // The ordinary profile buffers post-candidate blocks while Core 1
        // decides. The direct profile accounts for its intentional lockout
        // below, after the input-health check.
#if !defined(CRESCENDO_VERIFICATION_LOCKOUT) || !CRESCENDO_VERIFICATION_LOCKOUT
        if (g_verification_active.load(std::memory_order_acquire)) {
            g_verification_buffered_blocks.fetch_add(
                1, std::memory_order_relaxed);
        }
#endif
        for (size_t i = 0; i < count; ++i) {
            block.pcm[i] = static_cast<int16_t>(raw[i] >> 16);
        }
        const InputHealth health = measure_input_health(block);

        // Always consume the complete startup interval. Startup blocks are
        // intentionally discarded and can never restart I2S, otherwise every
        // reconstruction recreates the same transient forever.
        if (warmup_remaining > 0) {
            if (!input_hard_health_valid(health) &&
                warmup_remaining == kI2sWarmupBlocks) {
                ESP_LOGW(kTag,
                         "INPUT_WARMUP_DISCARD dc=%.5f ac_rms=%.5f rail=%" PRIu32
                         " zeros=%" PRIu32 " max_zero_run=%" PRIu32,
                         health.dc, health.ac_rms, health.near_rail,
                         health.zeros, health.longest_zero_run);
            }
            --warmup_remaining;
            if (warmup_remaining == 0) {
                health_window.reset();
                qualification_clean_blocks = 0;
                qualification_elapsed_blocks = 0;
                qualifying_input = true;
                ESP_LOGI(kTag,
                         "I2S INPUT QUALIFICATION - waiting for 0.5 clean seconds...");
            }
            continue;
        }

        // DC drift is not an I2S fault.  Wait for a short contiguous stable
        // dwell before calibration, but recreate the channel only for actual
        // electrical corruption (read failures, rails, zeros, clipping or
        // gross sustained DC).
        if (qualifying_input) {
            ++qualification_elapsed_blocks;
            const bool hard_healthy = input_hard_health_valid(health);
            const bool hard_recovery_required = health_window.observe(
                hard_healthy);
            if (hard_recovery_required) {
                (void)recover_input("POST_WARMUP_HARD_FAULT", false);
                continue;
            }
            qualification_clean_blocks = input_qualification_valid(health)
                ? qualification_clean_blocks + 1 : 0;
            if (qualification_elapsed_blocks % kInputHealthWindowBlocks == 0 &&
                qualification_clean_blocks < kInputQualificationCleanBlocks) {
                ESP_LOGW(kTag,
                         "INPUT_STABILIZING dc=%.5f ac_rms=%.5f clean=%" PRIu32
                         "/%u",
                         health.dc, health.ac_rms, qualification_clean_blocks,
                         static_cast<unsigned>(kInputQualificationCleanBlocks));
            }
            if (qualification_clean_blocks >= kInputQualificationCleanBlocks) {
                qualifying_input = false;
                health_window.reset();
                g_input_recovery_epoch.fetch_add(1, std::memory_order_release);
                ESP_LOGI(kTag,
                         "INPUT QUALIFIED dc=%.5f ac_rms=%.5f dwell_ms=%u",
                         health.dc, health.ac_rms,
                         static_cast<unsigned>(
                             kInputQualificationCleanBlocks * 50));
            }
            continue;
        }

        const bool hard_healthy = input_hard_health_valid(health);
        if (input_fault_latched) {
            healthy_blocks_after_fault = hard_healthy
                ? healthy_blocks_after_fault + 1 : 0;
            if (healthy_blocks_after_fault >= kInputHealthWindowBlocks) {
                input_fault_latched = false;
                healthy_blocks_after_fault = 0;
                g_input_recovery_attempts.store(0, std::memory_order_relaxed);
                health_window.reset();
                warmup_remaining = kI2sWarmupBlocks;
                ESP_LOGI(kTag,
                         "INPUT_FAULT_CLEARED - restarting guarded warmup");
            }
            continue;
        }

        if (!hard_healthy) {
            const bool first_in_window = health_window.invalid_count == 0;
            const bool recovery_required = health_window.observe(false);
            if (first_in_window || recovery_required) {
                ESP_LOGW(kTag,
                         "INPUT_HARD_FAULT dc=%.5f ac_rms=%.5f rail=%" PRIu32
                         " zeros=%" PRIu32 " max_zero_run=%" PRIu32
                         " window=%" PRIu32 "/%u",
                         health.dc, health.ac_rms, health.near_rail,
                         health.zeros, health.longest_zero_run,
                         health_window.invalid_count,
                         static_cast<unsigned>(health_window.filled));
            }
            if (recovery_required) {
                (void)recover_input("ROLLING_INPUT_HEALTH", false);
            }
            continue;
        }
        (void)health_window.observe(true);
        if (soft_dc_warning_cooldown > 0) --soft_dc_warning_cooldown;
        if (std::fabs(health.dc) >= kSoftDcDriftWarning &&
            soft_dc_warning_cooldown == 0) {
            ESP_LOGW(kTag,
                     "INPUT_DC_DRIFT dc=%.5f ac_rms=%.5f action=dc_block_only",
                     health.dc, health.ac_rms);
            soft_dc_warning_cooldown = kInputHealthWindowBlocks;
        }
        if (g_discard_for_command_boundary.load(std::memory_order_acquire)) {
            continue;
        }
#if defined(CRESCENDO_VERIFICATION_LOCKOUT) && CRESCENDO_VERIFICATION_LOCKOUT
        // The completed candidate has already been sealed in StreamingCore's
        // exact PCM spill. Core 1 reads it directly. Keep draining I2S and
        // checking input health, but do not retain post-candidate microphone
        // audio while Core 1 is blocked in the verifier. After a reject the
        // sequence gap causes a fresh-silence rearm, preserving calibration.
        if (g_verification_active.load(std::memory_order_acquire)) {
            g_verification_intentional_discards.fetch_add(
                1, std::memory_order_relaxed);
            continue;
        }
#endif
        // Ordinary profile: preserve post-candidate PCM through verification.
        // Direct profile: only normal scheduling/transport handoff uses this
        // small queue; its verification-time samples were counted and skipped.
#if CRESCENDO_CANARY
        const int64_t encode_start = esp_timer_get_time();
        // Idle blocks avoid compression work. Verification/backlog blocks keep
        // the same 48-slot capacity but allocate only their encoded payload.
        const bool compress = g_verification_active.load(std::memory_order_acquire) ||
                              uxQueueMessagesWaiting(g_audio_queue) > 0;
        const auto encoding = crescendo::queue_codec::plan(block.pcm.data(),compress);
        auto* queued = static_cast<QueuedAudio*>(heap_caps_malloc(
            sizeof(QueuedAudio)+encoding.bytes,MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT));
        if (queued) {
            queued->sequence=block.sequence; queued->read_end_us=read_end_us;
            queued->encoding=encoding;
            queued->crc=esp_rom_crc32_le(0,reinterpret_cast<const uint8_t*>(block.pcm.data()),sizeof(block.pcm));
            crescendo::queue_codec::encode(block.pcm.data(),encoding,queued->payload());
            (encoding.raw ? g_codec_raw_blocks : g_codec_compressed_blocks).fetch_add(1);
            g_codec_payload_bytes.fetch_add(encoding.bytes);
        }
        atomic_max(g_codec_encode_max_us,static_cast<uint32_t>(esp_timer_get_time()-encode_start));
        sample_canary_ram(); // includes the producer-owned packet before enqueue
#else
        auto* queued = static_cast<QueuedAudio*>(heap_caps_malloc(
            sizeof(AudioBlock), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
        if (queued) *queued = block;
#endif
        if (!queued || xQueueSend(g_audio_queue, &queued, 0) != pdTRUE) {
            if (queued) heap_caps_free(queued);
            const uint32_t dropped = g_dropped_audio_blocks.fetch_add(
                1, std::memory_order_relaxed) + 1;
#if CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
            if (dropped == 1 || dropped % 20 == 0) {
                ESP_LOGW(kTag, "audio queue overrun; total dropped blocks=%" PRIu32, dropped);
            }
#else
            (void)dropped;
#endif
        } else {
            const uint32_t depth = static_cast<uint32_t>(uxQueueMessagesWaiting(g_audio_queue));
            uint32_t previous = g_audio_queue_high_water.load(std::memory_order_relaxed);
            while (depth > previous && !g_audio_queue_high_water.compare_exchange_weak(
                    previous, depth, std::memory_order_relaxed)) {}
        }
    }
}

void detector_task(void*) {
    AudioBlock block{};
    QueuedAudio* queued_block = nullptr;
    uint64_t expected_audio_sequence = 0;
    uint32_t observed_command_boundary_epoch =
        g_command_boundary_epoch.load(std::memory_order_acquire);
    uint32_t observed_input_epoch = g_input_recovery_epoch.load(
        std::memory_order_acquire);
    uint32_t observed_audio_resync_epoch = g_audio_resync_epoch.load(std::memory_order_acquire);
    ESP_LOGI(kTag,
             "TASK_READY name=detector core=%d priority=%u",
             xPortGetCoreID(), static_cast<unsigned>(uxTaskPriorityGet(nullptr)));
#if CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
    uint64_t processing_us = 0;
    uint32_t blocks = 0;
    uint64_t maximum_block_us = 0;
    uint32_t interval_verify_generation =
        g_verification_generation.load(std::memory_order_relaxed);
    uint32_t interval_dropped_blocks =
        g_dropped_audio_blocks.load(std::memory_order_relaxed);
    int64_t interval_started_us = esp_timer_get_time();
#if CONFIG_FREERTOS_GENERATE_RUN_TIME_STATS
    WholeChipCpuSnapshot cpu_previous[2]{};
    bool cpu_previous_valid = sample_whole_chip_idle(cpu_previous);
#endif
#endif
#if CRESCENDO_CANARY
    uint32_t interval_activity_generation = g_activity_generation;
    bool interval_idle = g_idle_listening;
#endif
    while (true) {
        if (xQueueReceive(g_audio_queue, &queued_block, portMAX_DELAY) == pdTRUE) {
            if (!queued_block) continue;
#if CRESCENDO_CANARY
            block.sequence = queued_block->sequence;
            g_processing_read_end_us = queued_block->read_end_us;
            const bool decoded = crescendo::queue_codec::decode(
                queued_block->payload(),queued_block->encoding,block.pcm.data());
            const bool exact = decoded && queued_block->crc == esp_rom_crc32_le(
                0,reinterpret_cast<const uint8_t*>(block.pcm.data()),sizeof(block.pcm));
            if (!exact) {
                g_codec_errors.fetch_add(1); g_dropped_audio_blocks.fetch_add(1);
                heap_caps_free(queued_block); queued_block=nullptr;
                ESP_LOGE(kTag,"CANARY_CODEC_ERROR action=discard_and_resync");
                g_core->reset_after_audio_discontinuity();
                expected_audio_sequence=0;
                continue;
            }
            g_codec_checked.fetch_add(1);
#else
            block = *queued_block;
#endif
            heap_caps_free(queued_block);
            queued_block = nullptr;
            const uint32_t boundary_epoch = g_command_boundary_epoch.load(std::memory_order_acquire);
            if (boundary_epoch != observed_command_boundary_epoch) {
                observed_command_boundary_epoch = boundary_epoch;
                expected_audio_sequence = 0;
#if CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
                ESP_LOGI(kTag, "AUDIO_SEQUENCE_RESYNC reason=POST_BEEP_BOUNDARY");
#endif
            }
            const uint32_t current_audio_resync_epoch = g_audio_resync_epoch.load(
                std::memory_order_acquire);
            if (current_audio_resync_epoch != observed_audio_resync_epoch) {
                observed_audio_resync_epoch = current_audio_resync_epoch;
                expected_audio_sequence = 0;
#if CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
                ESP_LOGI(kTag, "AUDIO_SEQUENCE_RESYNC reason=VERIFICATION_BOUNDARY");
#endif
            }
            const uint32_t current_input_epoch = g_input_recovery_epoch.load(
                std::memory_order_acquire);
            if (current_input_epoch != observed_input_epoch) {
                observed_input_epoch = current_input_epoch;
                expected_audio_sequence = 0;
                g_core->reset();
                ESP_LOGW(kTag,
                         "CALIBRATION RESTARTED after input warmup epoch=%" PRIu32,
                         observed_input_epoch);
            }
            if (expected_audio_sequence != 0 &&
                block.sequence != expected_audio_sequence + 1) {
                ESP_LOGE(kTag,
                         "AUDIO_DISCONTINUITY expected=%" PRIu64
                         " received=%" PRIu64
                         " action=reset_candidate_state",
                         expected_audio_sequence + 1, block.sequence);
                // Never evaluate a candidate assembled across missing PCM.
                // A queue discontinuity is not evidence that the microphone or
                // acoustic background changed, so preserve healthy calibration
                // in the SUB250K/APPLIANCE path and only reset transient state.
#if defined(CRESCENDO_SUB250K) && CRESCENDO_SUB250K
                g_core->reset_after_audio_discontinuity();
                ESP_LOGW(kTag,
                         "AUDIO_DISCONTINUITY_RECOVERY calibration=preserved "
                         "action=fresh_silence_rearm");
#else
                g_core->reset();
#endif
            }
            expected_audio_sequence = block.sequence;
#if CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
            const int64_t started = esp_timer_get_time();
#endif
            if (!g_core->push_pcm16(block.pcm.data(), block.pcm.size())) {
                ESP_LOGE(kTag, "portable core rejected microphone block");
            } else {
            }
#if CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
            const uint64_t elapsed = static_cast<uint64_t>(
                esp_timer_get_time() - started);
            processing_us += elapsed;
            maximum_block_us = std::max(maximum_block_us, elapsed);
            if (elapsed >= 20000) {
                ESP_LOGW(kTag, "METRIC_SLOW_BLOCK_US=%" PRIu64, elapsed);
            }
            ++blocks;
            if (blocks == 20) {
                const int64_t now = esp_timer_get_time();
                const int64_t wall_us = std::max<int64_t>(1, now - interval_started_us);
                const double duty = 100.0 * static_cast<double>(processing_us) /
                                    static_cast<double>(wall_us);
                const bool idle_eligible =
                    interval_verify_generation ==
                    g_verification_generation.load(std::memory_order_relaxed)
                    && interval_dropped_blocks ==
                       g_dropped_audio_blocks.load(std::memory_order_relaxed)
                    && maximum_block_us < 10000
#if CRESCENDO_CANARY
                    && interval_idle && g_idle_listening
                    && interval_activity_generation == g_activity_generation
                    && wall_us >= 800000 && wall_us <= 1200000
                    && uxQueueMessagesWaiting(g_audio_queue) <= 1
#endif
                    ;
#if CONFIG_FREERTOS_GENERATE_RUN_TIME_STATS
                WholeChipCpuSnapshot cpu_current[2]{};
                const bool cpu_current_valid = sample_whole_chip_idle(cpu_current);
                double cpu_core0_pct = 0.0;
                double cpu_core1_pct = 0.0;
                const bool cpu_valid = cpu_previous_valid && cpu_current_valid &&
                    cpu_busy_pct(cpu_previous[0], cpu_current[0], cpu_core0_pct) &&
                    cpu_busy_pct(cpu_previous[1], cpu_current[1], cpu_core1_pct);
                if (cpu_valid) {
                    const double whole_chip_pct = (cpu_core0_pct + cpu_core1_pct) * 0.5;
                    const double max_core_pct = std::max(cpu_core0_pct, cpu_core1_pct);
                    ESP_LOGI(kTag,
                             "METRIC_WHOLE_CHIP_CPU_PCT=%.3f"
                             " METRIC_CORE0_CPU_PCT=%.3f METRIC_CORE1_CPU_PCT=%.3f"
                             " METRIC_MAX_CORE_CPU_PCT=%.3f"
                             " CPU_IDLE_ELIGIBLE=%d CPU_WINDOW_US=%" PRId64,
                             whole_chip_pct, cpu_core0_pct, cpu_core1_pct,
                             max_core_pct, idle_eligible ? 1 : 0,
                             cpu_current[1].wall_us - cpu_previous[1].wall_us);
                } else {
                    ESP_LOGW(kTag,
                             "METRIC_WHOLE_CHIP_CPU_SAMPLE_INVALID=1"
                             " CPU_IDLE_ELIGIBLE=0");
                }
                if (cpu_current_valid) {
                    cpu_previous[0] = cpu_current[0];
                    cpu_previous[1] = cpu_current[1];
                    cpu_previous_valid = true;
                } else {
                    cpu_previous_valid = false;
                }
#endif
                const size_t internal_free = heap_caps_get_free_size(
                    MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
                const size_t internal_min = heap_caps_get_minimum_free_size(
                    MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
                const size_t psram_free = heap_caps_get_free_size(
                    MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
                const uint32_t queue_depth = static_cast<uint32_t>(
                    uxQueueMessagesWaiting(g_audio_queue));
                ESP_LOGI(kTag,
                         "METRIC_DETECTOR_CPU_PCT=%.3f IDLE_ELIGIBLE=%d"
                         " MAX_BLOCK_US=%" PRIu64 " INTERNAL_FREE=%u"
                         " INTERNAL_MIN=%u PSRAM_FREE=%u INTERNAL_USED=%u"
                         " PSRAM_USED=%u AUDIO_STACK_WATERMARK=%u"
                         " DETECTOR_STACK_WATERMARK=%u"
                         " TRANSPORT_STACK_WATERMARK=%u DROPPED_BLOCKS=%" PRIu32
                         " VERIFY_BUFFERED_BLOCKS=%" PRIu32
                         " AUDIO_QUEUE_DEPTH=%" PRIu32
                         " AUDIO_QUEUE_HIGH_WATER=%" PRIu32
                         " AUDIO_QUEUE_AGE_MS=%" PRIu32
                         " TRANSPORT_QUEUE_DEPTH=%u"
                         " TRANSPORT_QUEUE_HIGH_WATER=%u"
                         " TRANSPORT_DROPPED=%" PRIu32
                         " INPUT_RECOVERIES_LIFETIME=%" PRIu32
                         " VERIFY_INTENTIONAL_DISCARDS=%" PRIu32,
                         duty, idle_eligible ? 1 : 0,
                         maximum_block_us,
                         static_cast<unsigned>(internal_free),
                         static_cast<unsigned>(internal_min),
                         static_cast<unsigned>(psram_free),
                         static_cast<unsigned>(g_internal_free_baseline > internal_free
                             ? g_internal_free_baseline - internal_free : 0),
                         static_cast<unsigned>(g_psram_free_baseline > psram_free
                             ? g_psram_free_baseline - psram_free : 0),
                         static_cast<unsigned>(uxTaskGetStackHighWaterMark(
                             g_audio_task_handle)),
                         static_cast<unsigned>(uxTaskGetStackHighWaterMark(nullptr)),
#if defined(CRESCENDO_APPLIANCE250K) && CRESCENDO_APPLIANCE250K
                         0u,  // boot-only transport task has already self-deleted
#else
                         static_cast<unsigned>(g_command_transport_task_handle
                             ? uxTaskGetStackHighWaterMark(g_command_transport_task_handle)
                             : 0u),
#endif
                         g_dropped_audio_blocks.load(std::memory_order_relaxed),
                         g_verification_buffered_blocks.load(
                             std::memory_order_relaxed),
                         queue_depth,
                         g_audio_queue_high_water.load(std::memory_order_relaxed),
                         queue_depth * 50,
                         0u,
                         0u,
                         g_command_transport_drops.load(
                             std::memory_order_relaxed),
                         g_input_recoveries.load(std::memory_order_relaxed),
                         g_verification_intentional_discards.load(std::memory_order_relaxed));
                processing_us = 0;
                maximum_block_us = 0;
                blocks = 0;
#if CRESCENDO_CANARY
                ESP_LOGI(kTag,"CANARY_QUEUE checked=%" PRIu32 " errors=%" PRIu32
                         " raw_blocks=%" PRIu32 " compressed_blocks=%" PRIu32
                         " payload_bytes=%" PRIu32 " encode_max_us=%" PRIu32,
                         g_codec_checked.load(),g_codec_errors.load(),g_codec_raw_blocks.load(),
                         g_codec_compressed_blocks.load(),g_codec_payload_bytes.load(),g_codec_encode_max_us.load());
                log_ram_snapshot(g_idle_listening ? "idle_periodic" : "active_periodic");
                interval_activity_generation=g_activity_generation;
                interval_idle=g_idle_listening;
#endif
                interval_verify_generation =
                    g_verification_generation.load(std::memory_order_relaxed);
                interval_dropped_blocks =
                    g_dropped_audio_blocks.load(std::memory_order_relaxed);
                interval_started_us = now;
            }
#endif
        }
    }
}

}  // namespace

extern "C" void app_main() {
    g_internal_free_baseline = heap_caps_get_free_size(
        MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    g_psram_free_baseline = heap_caps_get_free_size(
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
#if CRESCENDO_CANARY
    ESP_LOGI(kTag,"CANARY_BUILD=LOSSLESS_QUEUE_V1 ram_limit_bytes=256000 paired_capture=0 direct=0");
#endif
    ESP_LOGI(kTag, "========================================");
    ESP_LOGI(kTag,
             "CRESCENDO V6.3.2-RT3 READY - WIFI REMOTE ASR FIX 8");
    ESP_LOGI(kTag, "========================================");
#if CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
    ESP_LOGI(kTag, "target=ESP32-S3 N8R2 rate=%d", crescendo::kSampleRate);
#if defined(CRESCENDO_APPLIANCE250K) && CRESCENDO_APPLIANCE250K
    ESP_LOGI(kTag, "MEMORY_PROFILE=APPLIANCE250K");
#elif defined(CRESCENDO_PLATFORM250K) && CRESCENDO_PLATFORM250K
    ESP_LOGI(kTag, "MEMORY_PROFILE=PLATFORM250K");
#elif defined(CRESCENDO_MEMORY_PROFILE_SUB250K)
    ESP_LOGI(kTag, "MEMORY_PROFILE=SUB250K");
#elif defined(CRESCENDO_MEMORY_PROFILE_FULL)
    ESP_LOGI(kTag, "MEMORY_PROFILE=FULL");
#elif defined(CRESCENDO_MEMORY_PROFILE_PHASE_B)
    ESP_LOGI(kTag, "MEMORY_PROFILE=PHASE_B");
#elif defined(CRESCENDO_MEMORY_PROFILE_PHASE_A)
    ESP_LOGI(kTag, "MEMORY_PROFILE=PHASE_A");
#else
    ESP_LOGI(kTag, "MEMORY_PROFILE=SAFE");
#endif
#endif

    // The transcendental work that materializes the fixed Hann, FFT and SiLU
    // tables must finish before I2S and its realtime tasks are started.
    const int64_t tables_started_us = esp_timer_get_time();
    crescendo::initialize_frontend_runtime();
    crescendo::initialize_int8_candidate_runtime(
        crescendo::resource_budget::kMaximumCandidateFrames);
#if CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
    ESP_LOGI(kTag, "RUNTIME_TABLES_READY_US=%" PRId64,
             esp_timer_get_time() - tables_started_us);
#else
    (void)tables_started_us;
#endif

    crescendo::CommandSink sink{};
    sink.user = &g_command_sink;
    sink.begin = &EspCommandSink::begin;
    sink.write = &EspCommandSink::write;
    sink.end = &EspCommandSink::end;
    crescendo::CandidateSink candidate_sink{};
#if defined(CRESCENDO_PAIRED_CAPTURE) && CRESCENDO_PAIRED_CAPTURE
    static EspCandidateStore candidate_store;
    if (!candidate_store.init()) {
        ESP_LOGE(kTag, "CANDIDATE_STORE_INIT_FAILED");
        abort();
    }
    candidate_sink.user = &candidate_store;
    candidate_sink.begin = &EspCandidateStore::begin;
    candidate_sink.write = &EspCandidateStore::write;
    candidate_sink.finish = &EspCandidateStore::finish;
    ESP_LOGI(kTag, "CANDIDATE_PERSISTENCE=PAIRED_RAW_AND_MODEL_V3");
#else
    // RAM/latency measurement builds never write candidate PCM to flash.
#if CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
    ESP_LOGI(kTag, "CANDIDATE_PERSISTENCE=DISABLED_FOR_250K_TEST");
#endif
#endif
    g_core = new crescendo::StreamingCore();
    if (!g_core) abort();
    ESP_ERROR_CHECK(g_core->init(&on_event, nullptr, sink, candidate_sink)
                        ? ESP_OK : ESP_FAIL);

#if CONFIG_CRESCENDO_DIAGNOSTIC_LOGS
    ESP_LOGI(kTag,
             "INTERNAL_RAM_LIMIT_BYTES=%u DECLARED_INTERNAL_PEAK_BYTES=%u"
             " PSRAM_QUEUE_CAPACITY_BYTES=%u COMMAND_TRANSPORT_QUEUE_BYTES=%u"
             " AUDIO_QUEUE_MS=%u TRANSIENT_CANDIDATE_MAX_BYTES=%u",
             static_cast<unsigned>(
                 crescendo::resource_budget::kInternalLimitBytes),
             static_cast<unsigned>(
                 crescendo::resource_budget::kDeclaredInternalPeakBytes),
             static_cast<unsigned>(
                 crescendo::resource_budget::kQueuePayloadBytes),
             static_cast<unsigned>(
                 crescendo::resource_budget::kCommandTransportQueueBytes),
             static_cast<unsigned>(
                 crescendo::resource_budget::kAudioQueueBlocks * 50),
             static_cast<unsigned>(
                 crescendo::resource_budget::kTransientCandidatePcmBytes));
#endif

    // Descriptor queue only. PCM payload blocks are allocated in PSRAM on
    // demand and freed immediately after the detector receives them. The
    // descriptor capacity covers a 2.4 s verifier stall, but idle listening
    // reserves only the tiny pointer table -- not 2.4 s of PCM.
    g_audio_queue = xQueueCreateStatic(
        crescendo::resource_budget::kAudioQueueBlocks, sizeof(AudioBlock*),
        g_audio_queue_storage.data(), &g_audio_queue_state);
    if (!g_audio_queue) abort();
    log_ram_snapshot("post_app_init");

#if CONFIG_CRESCENDO_WAKE_GPIO >= 0
    gpio_config_t output{};
    output.pin_bit_mask = 1ULL << CONFIG_CRESCENDO_WAKE_GPIO;
    output.mode = GPIO_MODE_OUTPUT;
    ESP_ERROR_CHECK(gpio_config(&output));
    gpio_set_level(static_cast<gpio_num_t>(CONFIG_CRESCENDO_WAKE_GPIO), 0);
    const esp_timer_create_args_t feedback_timer_args = {
        .callback = &feedback_off,
        .arg = nullptr,
        .dispatch_method = ESP_TIMER_TASK,
        .name = "crescendo_feedback",
        .skip_unhandled_events = true,
    };
    ESP_ERROR_CHECK(esp_timer_create(
        &feedback_timer_args, &g_feedback_timer));
#endif

    g_transport_mutex = xSemaphoreCreateMutex();
    if (!g_transport_mutex) abort();

    init_i2s();
    xTaskCreatePinnedToCore(
                            audio_task, "crescendo_audio",
                            crescendo::resource_budget::kAudioTaskStackBytes,
                            nullptr, 24, &g_audio_task_handle, 0);
    xTaskCreatePinnedToCore(
                            detector_task, "crescendo_core",
                            crescendo::resource_budget::kDetectorTaskStackBytes,
                            nullptr, 10, &g_detector_task_handle, 1);
    // Start Wi-Fi only after both realtime audio tasks exist. Association and
    // DNS/socket work can then never delay microphone capture or detector
    // startup. The transport task stays on Core 0 below the audio task.
    if (xTaskCreatePinnedToCore(
            &command_transport_task, "crescendo_transport",
            crescendo::resource_budget::kCommandTransportTaskStackBytes,
            nullptr, 5, &g_command_transport_task_handle, 0) != pdPASS) {
        abort();
    }

    // Periodic SIH resource task intentionally omitted in this RAM smoke build.

}
