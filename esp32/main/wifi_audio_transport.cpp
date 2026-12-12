#include "wifi_audio_transport.h"

#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <inttypes.h>
#include <unistd.h>

#include "driver/ledc.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_rom_crc.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/task.h"
#include "lwip/inet.h"
#include "lwip/netdb.h"
#include "lwip/sockets.h"
#include "lwip/tcp.h"
#if !defined(CRESCENDO_PLATFORM250K) || !CRESCENDO_PLATFORM250K
#include "nvs_flash.h"
#endif
#include "sdkconfig.h"

namespace crescendo::wifi_transport {
namespace {

constexpr const char* kTag = "CRESCENDO_WIFI";
constexpr EventBits_t kWifiConnectedBit = BIT0;
constexpr size_t kHeaderBytes = 36;
constexpr size_t kAckBytes = 16;
constexpr uint8_t kProtocolVersion = 1;
constexpr uint32_t kReconnectPeriodMs = 1000;
constexpr int64_t kStreamingPowerHoldUs = 5000000;

enum class FrameType : uint8_t {
    Hello = 1,
    Activate = 2,
    Begin = 3,
    Audio = 4,
    End = 5,
};

EventGroupHandle_t g_wifi_events = nullptr;
esp_event_handler_instance_t g_wifi_handler{};
esp_event_handler_instance_t g_ip_handler{};
std::atomic<bool> g_endpoint_ready{false};
int g_socket = -1;
int64_t g_last_connect_attempt_us = 0;
bool g_initialized = false;
bool g_buzzer_initialized = false;
bool g_streaming_power = false;
int64_t g_streaming_power_deadline_us = 0;

void put_u16_be(uint8_t* out, uint16_t value) {
    out[0] = static_cast<uint8_t>((value >> 8) & 0xffu);
    out[1] = static_cast<uint8_t>(value & 0xffu);
}

void put_u32_be(uint8_t* out, uint32_t value) {
    out[0] = static_cast<uint8_t>((value >> 24) & 0xffu);
    out[1] = static_cast<uint8_t>((value >> 16) & 0xffu);
    out[2] = static_cast<uint8_t>((value >> 8) & 0xffu);
    out[3] = static_cast<uint8_t>(value & 0xffu);
}

uint32_t get_u32_be(const uint8_t* in) {
    return (static_cast<uint32_t>(in[0]) << 24) |
           (static_cast<uint32_t>(in[1]) << 16) |
           (static_cast<uint32_t>(in[2]) << 8) |
           static_cast<uint32_t>(in[3]);
}

uint32_t crc32_bytes(const uint8_t* data, size_t size) {
    // Same IEEE CRC32 as the previous private table, executed from ESP32-S3 ROM.
    return esp_rom_crc32_le(0, data, static_cast<uint32_t>(size));
}

void close_socket() {
    g_endpoint_ready.store(false, std::memory_order_release);
    if (g_socket >= 0) {
        ::shutdown(g_socket, SHUT_RDWR);
        ::close(g_socket);
        g_socket = -1;
    }
}

bool send_all(const uint8_t* data, size_t size) {
    size_t sent = 0;
    while (sent < size) {
        const int result = send(g_socket, data + sent, size - sent, 0);
        if (result <= 0) return false;
        sent += static_cast<size_t>(result);
    }
    return true;
}

bool receive_all(uint8_t* data, size_t size) {
    size_t received = 0;
    while (received < size) {
        const int result = recv(g_socket, data + received, size - received, 0);
        if (result <= 0) return false;
        received += static_cast<size_t>(result);
    }
    return true;
}

bool send_frame(FrameType type, uint32_t uid, uint32_t sequence,
                uint32_t event_ms, uint32_t arg0, uint32_t arg1,
                const uint8_t* payload, size_t payload_size,
                uint32_t payload_crc32) {
    std::array<uint8_t, kHeaderBytes> header{};
    std::memcpy(header.data(), "CRS1", 4);
    header[4] = static_cast<uint8_t>(type);
    header[5] = kProtocolVersion;
    put_u16_be(header.data() + 6, static_cast<uint16_t>(header.size()));
    put_u32_be(header.data() + 8, uid);
    put_u32_be(header.data() + 12, sequence);
    put_u32_be(header.data() + 16, event_ms);
    put_u32_be(header.data() + 20, arg0);
    put_u32_be(header.data() + 24, arg1);
    put_u32_be(header.data() + 28, static_cast<uint32_t>(payload_size));
    put_u32_be(header.data() + 32, payload_crc32);
    if (!send_all(header.data(), header.size())) return false;
    return payload_size == 0 || send_all(payload, payload_size);
}

bool receive_ack(FrameType expected, uint32_t uid) {
    std::array<uint8_t, kAckBytes> ack{};
    if (!receive_all(ack.data(), ack.size())) return false;
    if (std::memcmp(ack.data(), "CRA1", 4) != 0 ||
        ack[4] != static_cast<uint8_t>(expected) || ack[5] != 0 ||
        get_u32_be(ack.data() + 8) != uid) {
        return false;
    }
    return true;
}

void init_buzzer() {
#if CONFIG_CRESCENDO_FEEDBACK_TONES && CONFIG_CRESCENDO_BUZZER_GPIO >= 0
    if (g_buzzer_initialized) return;
    ledc_timer_config_t timer{};
    timer.speed_mode = LEDC_LOW_SPEED_MODE;
    timer.duty_resolution = LEDC_TIMER_10_BIT;
    timer.timer_num = LEDC_TIMER_0;
    timer.freq_hz = 1800;
    timer.clk_cfg = LEDC_AUTO_CLK;
    ESP_ERROR_CHECK(ledc_timer_config(&timer));
    ledc_channel_config_t channel{};
    channel.gpio_num = CONFIG_CRESCENDO_BUZZER_GPIO;
    channel.speed_mode = LEDC_LOW_SPEED_MODE;
    channel.channel = LEDC_CHANNEL_0;
    channel.intr_type = LEDC_INTR_DISABLE;
    channel.timer_sel = LEDC_TIMER_0;
    channel.duty = 0;
    channel.hpoint = 0;
    ESP_ERROR_CHECK(ledc_channel_config(&channel));
    g_buzzer_initialized = true;
#endif
}

void ready_tone() {
#if CONFIG_CRESCENDO_FEEDBACK_TONES && CONFIG_CRESCENDO_BUZZER_GPIO >= 0
    init_buzzer();
    ESP_ERROR_CHECK(ledc_set_freq(
        LEDC_LOW_SPEED_MODE, LEDC_TIMER_0, 1800));
    ESP_ERROR_CHECK(ledc_set_duty(
        LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0, 96));
    ESP_ERROR_CHECK(ledc_update_duty(
        LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0));
    vTaskDelay(pdMS_TO_TICKS(60));
    ESP_ERROR_CHECK(ledc_set_duty(
        LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0, 0));
    ESP_ERROR_CHECK(ledc_update_duty(
        LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0));
#endif
}

void wifi_event(void*, esp_event_base_t base, int32_t id, void*) {
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        (void)esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        if (g_wifi_events) xEventGroupClearBits(g_wifi_events, kWifiConnectedBit);
        close_socket();
        (void)esp_wifi_connect();
        ESP_LOGW(kTag, "WIFI_RECONNECTING");
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        if (g_wifi_events) xEventGroupSetBits(g_wifi_events, kWifiConnectedBit);
        ESP_LOGI(kTag, "WIFI_CONNECTED");
    }
}

bool connect_endpoint() {
    if (g_socket >= 0 && g_endpoint_ready.load(std::memory_order_acquire)) {
        return true;
    }
    if (!g_wifi_events ||
        !(xEventGroupGetBits(g_wifi_events) & kWifiConnectedBit)) {
        return false;
    }
    const int64_t now = esp_timer_get_time();
    if (g_last_connect_attempt_us != 0 &&
        now - g_last_connect_attempt_us <
            static_cast<int64_t>(kReconnectPeriodMs) * 1000) {
        return false;
    }
    g_last_connect_attempt_us = now;
    close_socket();

    char port[8]{};
    std::snprintf(port, sizeof(port), "%d", CONFIG_CRESCENDO_ASR_PORT);
    struct addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* addresses = nullptr;
    if (getaddrinfo(CONFIG_CRESCENDO_ASR_HOST, port, &hints, &addresses) != 0 ||
        !addresses) {
        ESP_LOGW(kTag, "ASR_DNS_FAILED host=%s", CONFIG_CRESCENDO_ASR_HOST);
        return false;
    }
    for (struct addrinfo* current = addresses; current;
         current = current->ai_next) {
        g_socket = socket(current->ai_family, current->ai_socktype,
                          current->ai_protocol);
        if (g_socket < 0) continue;
        int yes = 1;
        (void)setsockopt(g_socket, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
        struct timeval timeout{};
        timeout.tv_sec = 1;
        timeout.tv_usec = 0;
        (void)setsockopt(g_socket, SOL_SOCKET, SO_SNDTIMEO,
                         &timeout, sizeof(timeout));
        (void)setsockopt(g_socket, SOL_SOCKET, SO_RCVTIMEO,
                         &timeout, sizeof(timeout));
        if (connect(g_socket, current->ai_addr, current->ai_addrlen) == 0) break;
        close_socket();
    }
    freeaddrinfo(addresses);
    if (g_socket < 0) {
        ESP_LOGW(kTag, "ASR_ENDPOINT_RETRY host=%s port=%d",
                 CONFIG_CRESCENDO_ASR_HOST, CONFIG_CRESCENDO_ASR_PORT);
        return false;
    }
    const uint32_t event_ms = static_cast<uint32_t>(esp_timer_get_time() / 1000);
    if (!send_frame(FrameType::Hello, 0, 0, event_ms, 16000, 1,
                    nullptr, 0, 0) ||
        !receive_ack(FrameType::Hello, 0)) {
        ESP_LOGW(kTag, "ASR_HANDSHAKE_FAILED");
        close_socket();
        return false;
    }
    g_endpoint_ready.store(true, std::memory_order_release);
    ESP_LOGI(kTag, "ASR_ENDPOINT_READY host=%s port=%d protocol=binary_tcp_v1",
             CONFIG_CRESCENDO_ASR_HOST, CONFIG_CRESCENDO_ASR_PORT);
    return true;
}

bool guarded_send(FrameType type, uint32_t uid, uint32_t sequence,
                  uint32_t event_ms, uint32_t arg0, uint32_t arg1,
                  const uint8_t* payload, size_t payload_size,
                  uint32_t payload_crc32) {
    if (!connect_endpoint()) return false;
    if (send_frame(type, uid, sequence, event_ms, arg0, arg1,
                   payload, payload_size, payload_crc32)) {
        return true;
    }
    ESP_LOGW(kTag, "ASR_STREAM_DISCONNECTED uid=%" PRIu32, uid);
    close_socket();
    return false;
}

void set_streaming_power(bool enabled) {
    if (!g_initialized || enabled == g_streaming_power) {
        if (enabled) {
            g_streaming_power_deadline_us =
                esp_timer_get_time() + kStreamingPowerHoldUs;
        }
        return;
    }
    const wifi_ps_type_t mode = enabled ? WIFI_PS_NONE : WIFI_PS_MIN_MODEM;
    if (esp_wifi_set_ps(mode) == ESP_OK) {
        g_streaming_power = enabled;
        g_streaming_power_deadline_us = enabled
            ? esp_timer_get_time() + kStreamingPowerHoldUs : 0;
    }
}

}  // namespace

bool initialize() {
    if (g_initialized) return true;
#if !defined(CRESCENDO_PLATFORM250K) || !CRESCENDO_PLATFORM250K
    esp_err_t error = nvs_flash_init();
    if (error == ESP_ERR_NVS_NO_FREE_PAGES ||
        error == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        error = nvs_flash_init();
    }
    if (error != ESP_OK) return false;
#else
    // PLATFORM250K disables PHY calibration persistence and Wi-Fi NVS. The PHY
    // performs a full calibration at boot, trading ~100 ms boot time for zero
    // application NVS runtime/link dependency during steady-state listening.
    esp_err_t error = ESP_OK;
#endif
    error = esp_netif_init();
    if (error != ESP_OK && error != ESP_ERR_INVALID_STATE) return false;
    error = esp_event_loop_create_default();
    if (error != ESP_OK && error != ESP_ERR_INVALID_STATE) return false;
    g_wifi_events = xEventGroupCreate();
    if (!g_wifi_events) return false;
    if (!esp_netif_create_default_wifi_sta()) return false;
    wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
    if (esp_wifi_init(&init) != ESP_OK) return false;
#if defined(CRESCENDO_SUB250K) && CRESCENDO_SUB250K
    // Credentials and mode are supplied by firmware on every boot. Keep the
    // station configuration in RAM so the SUB250K sdkconfig can disable the
    // Wi-Fi driver's NVS persistence without changing connection behavior.
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
#endif
    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event, nullptr, &g_wifi_handler));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event, nullptr, &g_ip_handler));
    wifi_config_t config{};
    std::snprintf(reinterpret_cast<char*>(config.sta.ssid),
                  sizeof(config.sta.ssid), "%s", CONFIG_CRESCENDO_WIFI_SSID);
    std::snprintf(reinterpret_cast<char*>(config.sta.password),
                  sizeof(config.sta.password), "%s",
                  CONFIG_CRESCENDO_WIFI_PASSWORD);
    config.sta.threshold.authmode = WIFI_AUTH_WPA2_PSK;
    config.sta.pmf_cfg.capable = true;
    config.sta.pmf_cfg.required = false;
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &config));
    ESP_ERROR_CHECK(esp_wifi_start());
#if defined(CRESCENDO_PLATFORM250K) && CRESCENDO_PLATFORM250K
    ESP_LOGI(kTag, "PLATFORM250K_NVS_BYPASS full_phy_calibration=1");
#endif
#if defined(CRESCENDO_SUB250K) && CRESCENDO_SUB250K && (!defined(CRESCENDO_PLATFORM250K) || !CRESCENDO_PLATFORM250K)
    // nvs_flash_init() is still available to the PHY/Wi-Fi bring-up above.
    // With Wi-Fi persistence disabled and no later application NVS consumer,
    // release its runtime bookkeeping before continuous listening begins.
    const esp_err_t nvs_release = nvs_flash_deinit();
    if (nvs_release == ESP_OK) {
        ESP_LOGI(kTag, "NVS_RUNTIME_RELEASED profile=SUB250K");
    } else {
        ESP_LOGW(kTag, "NVS_RUNTIME_RELEASE_SKIPPED err=%s",
                 esp_err_to_name(nvs_release));
    }
#endif
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_MIN_MODEM));
    g_initialized = true;
    ESP_LOGI(kTag, "WIFI_START ssid=%s", CONFIG_CRESCENDO_WIFI_SSID);
    return true;
}

#if CRESCENDO_CANARY
namespace {
uint32_t g_canary_uid=0;
int64_t g_canary_decision_us=0;
bool g_canary_first_audio=false;
}
void canary_decision(uint32_t uid, int64_t decision_us) {
    g_canary_uid=uid; g_canary_decision_us=decision_us; g_canary_first_audio=false;
}
#endif

bool activate(uint32_t uid, uint32_t event_ms, uint32_t sample_rate) {
    // Wake the radio fully only for the active ASR exchange. Idle listening
    // returns to minimum modem sleep after END or the safety deadline.
    set_streaming_power(true);
    bool acknowledged = false;
    for (int attempt = 0; attempt < 2 && !acknowledged; ++attempt) {
        acknowledged = guarded_send(
            FrameType::Activate, uid, 0, event_ms, sample_rate, 1,
            nullptr, 0, 0) && receive_ack(FrameType::Activate, uid);
        if (!acknowledged) {
            close_socket();
            g_last_connect_attempt_us = 0;
            if (attempt == 0) vTaskDelay(pdMS_TO_TICKS(20));
        }
    }
    if (!acknowledged) {
        close_socket();
        ESP_LOGW(kTag, "ASR_SESSION_NOT_READY uid=%" PRIu32, uid);
        return false;
    }
#if CRESCENDO_CANARY
    if (uid==g_canary_uid && g_canary_decision_us>0)
        ESP_LOGI(kTag,"CANARY_ASR_READY uid=%" PRIu32 " decision_to_ack_us=%" PRId64,
                 uid,esp_timer_get_time()-g_canary_decision_us);
#endif
    const uint32_t now_ms = static_cast<uint32_t>(esp_timer_get_time() / 1000);
    const uint32_t activation_ms = now_ms - event_ms;
    ESP_LOGW(kTag,
             "ASR_SESSION_READY uid=%" PRIu32 " activation_ms=%" PRIu32,
             uid, activation_ms);
    // The beep is the explicit user readiness cue in this build. Once the
    // already-established ASR endpoint acknowledges activation, always emit it.
    ready_tone();
    return true;
}

bool begin(uint32_t uid, uint32_t event_ms, uint32_t sample_rate) {
    set_streaming_power(true);
    return guarded_send(FrameType::Begin, uid, 0, event_ms, sample_rate, 1,
                        nullptr, 0, 0);
}

bool audio(uint32_t uid, uint32_t sequence, uint32_t event_ms,
           const int16_t* pcm, size_t samples) {
    if (!pcm || samples == 0) return true;
    set_streaming_power(true);
    const auto* bytes = reinterpret_cast<const uint8_t*>(pcm);
    const size_t size = samples * sizeof(int16_t);
    const bool sent = guarded_send(FrameType::Audio, uid, sequence, event_ms,
                                   static_cast<uint32_t>(samples), 0,
                                   bytes, size, crc32_bytes(bytes, size));
#if CRESCENDO_CANARY
    if (sent && uid==g_canary_uid && !g_canary_first_audio) {
        g_canary_first_audio=true;
        ESP_LOGI(kTag,"CANARY_ASR_FIRST_SEND uid=%" PRIu32 " decision_to_first_send_us=%" PRId64,
                 uid,esp_timer_get_time()-g_canary_decision_us);
    }
#endif
    return sent;
}

bool end(uint32_t uid, uint32_t event_ms, uint32_t total_samples,
         uint32_t trim_samples, uint32_t whole_crc32) {
    const bool sent = guarded_send(FrameType::End, uid, 0, event_ms,
                                   total_samples, trim_samples,
                                   nullptr, 0, whole_crc32);
    // Mirror the readiness cue at the end of a successfully handed-off stream.
    if (sent) ready_tone();
    set_streaming_power(false);
    return sent;
}

bool endpoint_ready() {
    return g_endpoint_ready.load(std::memory_order_acquire);
}

void service() {
    if (!g_initialized) return;
    if (g_streaming_power && g_streaming_power_deadline_us != 0 &&
        esp_timer_get_time() >= g_streaming_power_deadline_us) {
        set_streaming_power(false);
    }
    (void)connect_endpoint();
}

void shutdown() {
    close_socket();
}

}  // namespace crescendo::wifi_transport
