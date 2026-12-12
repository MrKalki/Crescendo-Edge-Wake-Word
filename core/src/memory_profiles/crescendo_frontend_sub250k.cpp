#include "crescendo_frontend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>

#if defined(ESP_PLATFORM)
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#endif

#include "model_data.h"

namespace crescendo {
namespace {

constexpr float kPi = 3.14159265358979323846f;

std::array<float, kWindowSize> g_hann_window{};
// One entry for every butterfly position across the nine FFT stages.  V6.3.2
// previously regenerated the same powers from the per-stage root in every
// 512-point transform.  Building the powers once uses the identical recurrence
// and removes that repeated work from every realtime frame.
std::array<uint16_t, kMelBands> g_mel_first_bin{};
std::array<uint16_t, kMelBands> g_mel_last_bin{};
bool g_frontend_tables_ready = false;

void initialize_frontend_tables() {
    if (g_frontend_tables_ready) return;
    for (int i = 0; i < kWindowSize; ++i) {
        g_hann_window[i] = 0.5f - 0.5f * std::cos(
            2.0f * kPi * i / kWindowSize);
    }
    // The generated triangular filters are exactly zero outside one compact
    // range.  Remember those ranges once so realtime extraction does not do
    // 24 * 257 zero multiplies for every frame.  The accumulated non-zero
    // values and their order are unchanged.
    for (int m = 0; m < kMelBands; ++m) {
        const float* filter = kMelFilterbank + m * (kFftSize / 2 + 1);
        int first = 0;
        int last = kFftSize / 2;
        while (first <= last && filter[first] == 0.0f) ++first;
        while (last >= first && filter[last] == 0.0f) --last;
        g_mel_first_bin[m] = static_cast<uint16_t>(first);
        g_mel_last_bin[m] = static_cast<uint16_t>(std::max(first, last));
    }
    g_frontend_tables_ready = true;
}

const std::array<float, kWindowSize>& hann_window() {
    initialize_frontend_tables();
    return g_hann_window;
}

void fft512(std::array<std::complex<float>, kFftSize>& a) {
    for (int i = 1, j = 0; i < kFftSize; ++i) {
        int bit = kFftSize >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (int len = 2; len <= kFftSize; len <<= 1) {
        const float angle = -2.0f * kPi / static_cast<float>(len);
        const std::complex<float> root(std::cos(angle), std::sin(angle));
        for (int i = 0; i < kFftSize; i += len) {
            std::complex<float> value(1.0f, 0.0f);
            for (int j = 0; j < len / 2; ++j) {
                const auto u = a[i + j];
                const auto v = a[i + j + len / 2] * value;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                value *= root;
            }
        }
    }
}

struct FloatView {
    const float* data;
    int size;
    float get(int index) const { return data[index]; }
};

struct Pcm16View {
    const int16_t* data;
    int size;
    float get(int index) const {
        return static_cast<float>(data[index]) * (1.0f / 32768.0f);
    }
};

struct Pcm16ReaderView {
    Pcm16Reader reader;
    const void* context;
    int size;
    float get(int index) const {
        return static_cast<float>(reader(context, index)) * (1.0f / 32768.0f);
    }
};

template <typename Base>
struct CenteredView {
    const Base& base;
    float mean;
    int size;
    float get(int index) const { return base.get(index) - mean; }
};

template <typename View>
std::vector<float> frame_rms_centered(const View& y,
                                      int frame_length, int hop) {
    const int n = y.size;
    const int pad = frame_length / 2;
    const int frames = 1 + n / hop;
    std::vector<float> values(frames, 0.0f);
    for (int f = 0; f < frames; ++f) {
        const int start = f * hop - pad;
        double sum = 0.0;
        for (int j = 0; j < frame_length; ++j) {
            const int i = start + j;
            const float v = (i >= 0 && i < n) ? y.get(i) : 0.0f;
            sum += static_cast<double>(v) * v;
        }
        values[f] = std::sqrt(static_cast<float>(sum / frame_length));
    }
    return values;
}

template <typename View>
std::pair<int, int> trim_range(const View& y, float top_db) {
    const int n = y.size;
    auto values = frame_rms_centered(y, 2048, 512);
    const float peak = *std::max_element(values.begin(), values.end());
    if (peak <= 1.0e-12f) return {0, n};  // librosa leaves uniform silence untrimmed.
    const float threshold = peak * std::pow(10.0f, -top_db / 20.0f);
    int first = -1;
    int last = -1;
    for (int i = 0; i < static_cast<int>(values.size()); ++i) {
        if (values[i] > threshold) {
            if (first < 0) first = i;
            last = i;
        }
    }
    if (first < 0) return {0, 0};
    return {first * 512, std::min(n, (last + 1) * 512)};
}

template <typename View>
std::vector<SegmentRange> nonsilent_intervals(const View& y, float top_db) {
    const int n = y.size;
    auto values = frame_rms_centered(y, 400, 160);
    const float peak = *std::max_element(values.begin(), values.end());
    const float threshold = peak <= 1.0e-12f
                                ? -1.0f
                                : peak * std::pow(10.0f, -top_db / 20.0f);
    std::vector<SegmentRange> intervals;
    int run_start = -1;
    for (int i = 0; i <= static_cast<int>(values.size()); ++i) {
        const bool active = i < static_cast<int>(values.size()) && values[i] > threshold;
        if (active && run_start < 0) run_start = i;
        if (!active && run_start >= 0) {
            intervals.push_back({run_start * 160, std::min(n, i * 160), true});
            run_start = -1;
        }
    }
    return intervals;
}

int interval_distance(const SegmentRange& r, int point) {
    if (point >= r.start && point <= r.end) return 0;
    return point < r.start ? r.start - point : point - r.end;
}

template <typename View>
bool exact_live_preprocess_view(const View& audio,
                                std::vector<float>& features, int& frames,
                                FrontendMetadata* metadata = nullptr,
                                Pcm16Retire retire = nullptr,
                                void* retire_context = nullptr) {
    // SUB250K never carries a max-sized feature reservation across passes.
    // Release any stale capacity first, then allocate only the exact frame
    // count below. This changes allocation lifetime only, not feature math.
    std::vector<float>().swap(features);
    frames = 0;
    const int samples = audio.size;
    if (samples < static_cast<int>(0.20f * kSampleRate)) return false;

    double mean_acc = 0.0;
    for (int i = 0; i < samples; ++i) mean_acc += audio.get(i);
    const float mean = static_cast<float>(mean_acc / samples);
    const CenteredView<View> centered{audio, mean, samples};

    auto tr = trim_range(centered, 38.0f);
    int start = 0;
    int end = samples;
    if (tr.second - tr.first >= static_cast<int>(0.20f * kSampleRate)) {
        start = tr.first;
        end = tr.second;
    }
    const int n = end - start;
    if (n < kFftSize) return false;
    if (metadata) {
        metadata->start_sample = start;
        metadata->end_sample = end;
    }

    float peak = 0.0f;
    for (int i = start; i < end; ++i) {
        peak = std::max(peak, std::fabs(centered.get(i)));
    }
    const float scale = peak > 1.0e-6f ? 1.0f / std::max(peak, 0.2f) : 1.0f;

    frames = 1 + (n - kFftSize) / kHopSize;
    if (frames < 6) return false;
    // Allocate exactly the normalized tensor required by this candidate.
    // FULL reserved kMaximumNormalizedFrames; SUB250K deliberately does not.
    features.resize(static_cast<size_t>(frames) * kMelBands, 0.0f);
    std::array<std::complex<float>, kFftSize> fft{};
    std::array<float, kFftSize / 2 + 1> magnitude{};

    constexpr int window_left = (kFftSize - kWindowSize) / 2;
    const auto& hann = hann_window();
    for (int t = 0; t < frames; ++t) {
        const int frame_start = start + t * kHopSize;
        for (int i = 0; i < kFftSize; ++i) {
            float v = 0.0f;
            const int w = i - window_left;
            if (w >= 0 && w < kWindowSize) {
                v = centered.get(frame_start + i) * scale * hann[w];
            }
            fft[i] = std::complex<float>(v, 0.0f);
        }
        fft512(fft);
        for (int k = 0; k <= kFftSize / 2; ++k) {
            const float re = fft[k].real();
            const float im = fft[k].imag();
            magnitude[k] = std::sqrt(re * re + im * im);
        }
        for (int m = 0; m < kMelBands; ++m) {
            const float* filter = kMelFilterbank + m * (kFftSize / 2 + 1);
            float sum = 0.0f;
            const int first = g_mel_first_bin[m];
            const int last = g_mel_last_bin[m];
            for (int k = first; k <= last; ++k) {
                sum += filter[k] * magnitude[k];
            }
            features[t * kMelBands + m] = std::max(0.0f, sum);
        }
        // No later STFT frame can read samples before the next frame start.
        // The hook is enabled only for final non-audit verification, allowing
        // lossless spill blocks to be returned to the heap while the feature
        // tensor is being constructed.
        if (retire) {
            const int retire_before = std::min(end, start + (t + 1) * kHopSize);
            retire(retire_context, retire_before);
        }
#if defined(ESP_PLATFORM)
        // Service IDLE1 by elapsed time rather than adding one fixed tick every
        // eight frames. This keeps the watchdog healthy without imposing an
        // artificial frame-count latency floor.
        static int64_t last_idle_service_us = 0;
        const int64_t now_us = esp_timer_get_time();
        if (last_idle_service_us == 0 ||
            now_us - last_idle_service_us >= 20000) {
            vTaskDelay(1);
            last_idle_service_us = esp_timer_get_time();
        }
#endif
    }
    if (retire) retire(retire_context, end);

    const float t_frames = 0.4f * kSampleRate / kHopSize;
    const float b = (std::sqrt(1.0f + 4.0f * t_frames * t_frames) - 1.0f)
                    / (2.0f * t_frames * t_frames);
    const float sqrt_bias = std::sqrt(2.0f);
    for (int m = 0; m < kMelBands; ++m) {
        float smooth = (1.0f - b) + b * features[m];
        for (int t = 0; t < frames; ++t) {
            const float s = features[t * kMelBands + m];
            if (t > 0) smooth = (1.0f - b) * smooth + b * s;
            // Algebraically identical PCEN form with fewer transcendental
            // calls: log(eps)+log1p(x/eps)=log(eps+x), and
            // expm1(0.5*log1p(x))=sqrt(1+x)-1.
            const float gain = std::exp(
                -0.98f * std::log(1.0e-6f + smooth));
            features[t * kMelBands + m] = sqrt_bias *
                (std::sqrt(1.0f + s * gain / 2.0f) - 1.0f);
        }
    }

    for (int m = 0; m < kMelBands; ++m) {
        double mu = 0.0;
        for (int t = 0; t < frames; ++t) mu += features[t * kMelBands + m];
        mu /= frames;
        double var = 0.0;
        for (int t = 0; t < frames; ++t) {
            const double d = features[t * kMelBands + m] - mu;
            var += d * d;
        }
        const float denom = static_cast<float>(std::sqrt(var / frames)) + 1.0e-3f;
        for (int t = 0; t < frames; ++t) {
            features[t * kMelBands + m] =
                (features[t * kMelBands + m] - static_cast<float>(mu)) / denom;
        }
    }
    return true;
}

template <typename View>
SegmentRange isolate_triggered_utterance_view(
    const View& audio, int trigger_index, float top_db, float padding_s,
    float merge_gap_s, float min_speech_s, float max_candidate_s) {
    SegmentRange invalid;
    const int samples = audio.size;
    if (samples < static_cast<int>(0.20f * kSampleRate)) return invalid;
    auto intervals = nonsilent_intervals(audio, top_db);
    if (intervals.empty()) return invalid;

    std::vector<SegmentRange> merged;
    const int max_gap = static_cast<int>(std::lround(merge_gap_s * kSampleRate));
    for (const auto& r : intervals) {
        if (merged.empty() || r.start - merged.back().end > max_gap) merged.push_back(r);
        else merged.back().end = std::max(merged.back().end, r.end);
    }
    const int min_speech = static_cast<int>(std::lround(min_speech_s * kSampleRate));
    merged.erase(std::remove_if(merged.begin(), merged.end(),
                                [=](const SegmentRange& r) {
                                    return r.end - r.start < min_speech;
                                }),
                 merged.end());
    if (merged.empty()) return invalid;

    int best = 0;
    int best_distance = std::numeric_limits<int>::max();
    int best_length = std::numeric_limits<int>::max();
    for (int i = 0; i < static_cast<int>(merged.size()); ++i) {
        const int d = interval_distance(merged[i], trigger_index);
        const int len = merged[i].end - merged[i].start;
        if (d < best_distance ||
            (d == 0 && best_distance == 0 && len < best_length)) {
            best = i;
            best_distance = d;
            best_length = len;
        }
    }

    const int pad = static_cast<int>(std::lround(padding_s * kSampleRate));
    int start = std::max(0, merged[best].start - pad);
    int end = std::min(samples, merged[best].end + pad);
    const int max_n = static_cast<int>(std::lround(max_candidate_s * kSampleRate));
    if (end - start > max_n) {
        int desired_end = std::min(
            end, trigger_index + static_cast<int>(0.35f * kSampleRate));
        int desired_start = desired_end - max_n;
        if (desired_start < start) {
            desired_start = start;
            desired_end = std::min(end, start + max_n);
        }
        start = std::max(start, desired_start);
        end = std::min(end, desired_end);
    }
    if (end - start < min_speech) return invalid;
    return {start, end, true};
}

}  // namespace

void initialize_frontend_runtime() {
    initialize_frontend_tables();
}

float rms(const float* x, int n) {
    if (x == nullptr || n <= 0) return 0.0f;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += static_cast<double>(x[i]) * x[i];
    return std::sqrt(static_cast<float>(sum / n + 1.0e-12));
}

float rms_pcm16(const int16_t* x, int n) {
    if (x == nullptr || n <= 0) return 0.0f;
    double sum = 0.0;
    constexpr double scale = 1.0 / 32768.0;
    for (int i = 0; i < n; ++i) {
        const double value = static_cast<double>(x[i]) * scale;
        sum += value * value;
    }
    return std::sqrt(static_cast<float>(sum / n + 1.0e-12));
}

bool exact_live_preprocess(const float* audio, int samples,
                           std::vector<float>& features, int& frames) {
    if (audio == nullptr) return false;
    return exact_live_preprocess_view(FloatView{audio, samples}, features, frames);
#if 0
    features.clear();
    frames = 0;
    if (audio == nullptr || samples < static_cast<int>(0.20f * kSampleRate)) return false;

    double mean_acc = 0.0;
    for (int i = 0; i < samples; ++i) mean_acc += audio[i];
    const float mean = static_cast<float>(mean_acc / samples);
    std::vector<float> centered(samples);
    for (int i = 0; i < samples; ++i) centered[i] = audio[i] - mean;

    auto tr = trim_range(centered.data(), samples, 38.0f);
    int start = 0;
    int end = samples;
    if (tr.second - tr.first >= static_cast<int>(0.20f * kSampleRate)) {
        start = tr.first;
        end = tr.second;
    }
    const int n = end - start;
    if (n < kFftSize) return false;

    float peak = 0.0f;
    for (int i = start; i < end; ++i) peak = std::max(peak, std::fabs(centered[i]));
    const float scale = peak > 1.0e-6f ? 1.0f / std::max(peak, 0.2f) : 1.0f;

    frames = 1 + (n - kFftSize) / kHopSize;
    if (frames < 6) return false;
    std::vector<float> mel(static_cast<size_t>(frames) * kMelBands, 0.0f);
    std::array<std::complex<float>, kFftSize> fft{};
    std::array<float, kFftSize / 2 + 1> magnitude{};

    constexpr int window_left = (kFftSize - kWindowSize) / 2;
    for (int t = 0; t < frames; ++t) {
        const int frame_start = start + t * kHopSize;
        for (int i = 0; i < kFftSize; ++i) {
            float v = 0.0f;
            const int w = i - window_left;
            if (w >= 0 && w < kWindowSize) {
                const float hann = 0.5f - 0.5f * std::cos(2.0f * kPi * w / kWindowSize);
                v = centered[frame_start + i] * scale * hann;
            }
            fft[i] = std::complex<float>(v, 0.0f);
        }
        fft512(fft);
        for (int k = 0; k <= kFftSize / 2; ++k) magnitude[k] = std::abs(fft[k]);
        for (int m = 0; m < kMelBands; ++m) {
            const float* filter = kMelFilterbank + m * (kFftSize / 2 + 1);
            float sum = 0.0f;
            for (int k = 0; k <= kFftSize / 2; ++k) sum += filter[k] * magnitude[k];
            mel[t * kMelBands + m] = std::max(0.0f, sum);
        }
    }

    const float t_frames = 0.4f * kSampleRate / kHopSize;
    const float b = (std::sqrt(1.0f + 4.0f * t_frames * t_frames) - 1.0f)
                    / (2.0f * t_frames * t_frames);
    const float sqrt_bias = std::sqrt(2.0f);
    features.assign(static_cast<size_t>(frames) * kMelBands, 0.0f);
    for (int m = 0; m < kMelBands; ++m) {
        float smooth = (1.0f - b) + b * mel[m];  // scipy.signal.lfilter_zi behavior.
        for (int t = 0; t < frames; ++t) {
            const float s = mel[t * kMelBands + m];
            if (t > 0) smooth = (1.0f - b) * smooth + b * s;
            const float gain = std::exp(-0.98f * (std::log(1.0e-6f) + std::log1p(smooth / 1.0e-6f)));
            features[t * kMelBands + m] = sqrt_bias * std::expm1(0.5f * std::log1p(s * gain / 2.0f));
        }
    }

    for (int m = 0; m < kMelBands; ++m) {
        double mu = 0.0;
        for (int t = 0; t < frames; ++t) mu += features[t * kMelBands + m];
        mu /= frames;
        double var = 0.0;
        for (int t = 0; t < frames; ++t) {
            const double d = features[t * kMelBands + m] - mu;
            var += d * d;
        }
        const float denom = static_cast<float>(std::sqrt(var / frames)) + 1.0e-3f;
        for (int t = 0; t < frames; ++t) {
            features[t * kMelBands + m] =
                (features[t * kMelBands + m] - static_cast<float>(mu)) / denom;
        }
    }
    return true;
#endif
}

bool exact_live_preprocess_pcm16(const int16_t* audio, int samples,
                                 std::vector<float>& features, int& frames) {
    if (audio == nullptr) return false;
    return exact_live_preprocess_view(Pcm16View{audio, samples}, features, frames);
}

bool exact_live_preprocess_pcm16_reader(
    Pcm16Reader reader, const void* context, int samples,
    std::vector<float>& features, int& frames,
    FrontendMetadata* metadata) {
    if (reader == nullptr) return false;
    return exact_live_preprocess_view(
        Pcm16ReaderView{reader, context, samples}, features, frames, metadata);
}

bool exact_live_preprocess_pcm16_reader_retiring(
    Pcm16Reader reader, const void* context, int samples,
    std::vector<float>& features, int& frames,
    FrontendMetadata* metadata, Pcm16Retire retire, void* retire_context) {
    if (reader == nullptr) return false;
    return exact_live_preprocess_view(
        Pcm16ReaderView{reader, context, samples}, features, frames, metadata,
        retire, retire_context);
}

SegmentRange isolate_triggered_utterance(const float* audio, int samples,
                                         int trigger_index, float top_db,
                                         float padding_s, float merge_gap_s,
                                         float min_speech_s, float max_candidate_s) {
    if (audio == nullptr) return {};
    return isolate_triggered_utterance_view(
        FloatView{audio, samples}, trigger_index, top_db, padding_s,
        merge_gap_s, min_speech_s, max_candidate_s);
#if 0
    SegmentRange invalid;
    if (audio == nullptr || samples < static_cast<int>(0.20f * kSampleRate)) return invalid;
    auto intervals = nonsilent_intervals(audio, samples, top_db);
    if (intervals.empty()) return invalid;

    std::vector<SegmentRange> merged;
    const int max_gap = static_cast<int>(std::lround(merge_gap_s * kSampleRate));
    for (const auto& r : intervals) {
        if (merged.empty() || r.start - merged.back().end > max_gap) merged.push_back(r);
        else merged.back().end = std::max(merged.back().end, r.end);
    }
    const int min_speech = static_cast<int>(std::lround(min_speech_s * kSampleRate));
    merged.erase(std::remove_if(merged.begin(), merged.end(),
                                [=](const SegmentRange& r) { return r.end - r.start < min_speech; }),
                 merged.end());
    if (merged.empty()) return invalid;

    int best = 0;
    int best_distance = std::numeric_limits<int>::max();
    int best_length = std::numeric_limits<int>::max();
    for (int i = 0; i < static_cast<int>(merged.size()); ++i) {
        const int d = interval_distance(merged[i], trigger_index);
        const int len = merged[i].end - merged[i].start;
        if (d < best_distance || (d == 0 && best_distance == 0 && len < best_length)) {
            best = i;
            best_distance = d;
            best_length = len;
        }
    }

    const int pad = static_cast<int>(std::lround(padding_s * kSampleRate));
    int start = std::max(0, merged[best].start - pad);
    int end = std::min(samples, merged[best].end + pad);
    const int max_n = static_cast<int>(std::lround(max_candidate_s * kSampleRate));
    if (end - start > max_n) {
        int desired_end = std::min(end, trigger_index + static_cast<int>(0.35f * kSampleRate));
        int desired_start = desired_end - max_n;
        if (desired_start < start) {
            desired_start = start;
            desired_end = std::min(end, start + max_n);
        }
        start = std::max(start, desired_start);
        end = std::min(end, desired_end);
    }
    if (end - start < min_speech) return invalid;
    return {start, end, true};
#endif
}

SegmentRange isolate_triggered_utterance_pcm16(
    const int16_t* audio, int samples, int trigger_index, float top_db,
    float padding_s, float merge_gap_s,
    float min_speech_s, float max_candidate_s) {
    if (audio == nullptr) return {};
    return isolate_triggered_utterance_view(
        Pcm16View{audio, samples}, trigger_index, top_db, padding_s,
        merge_gap_s, min_speech_s, max_candidate_s);
}

SegmentRange isolate_triggered_utterance_pcm16_reader(
    Pcm16Reader reader, const void* context, int samples, int trigger_index,
    float top_db, float padding_s, float merge_gap_s,
    float min_speech_s, float max_candidate_s) {
    if (reader == nullptr) return {};
    return isolate_triggered_utterance_view(
        Pcm16ReaderView{reader, context, samples}, trigger_index, top_db,
        padding_s, merge_gap_s, min_speech_s, max_candidate_s);
}

}  // namespace crescendo
