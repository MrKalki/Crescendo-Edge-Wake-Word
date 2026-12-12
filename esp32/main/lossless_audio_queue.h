#pragma once
// Independent 800-sample blocks. No audio scaling, quantization or prediction loss.
// A raw fallback bounds storage for high-entropy input; no temporary PCM buffer.
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace crescendo::queue_codec {
constexpr size_t kSamples = 800;
constexpr size_t kRawBytes = kSamples * sizeof(int16_t);
struct Plan { uint16_t bytes; uint8_t k; bool raw; };
inline uint32_t residual(const int16_t* pcm, size_t i) {
    const int32_t p1 = i ? pcm[i-1] : 0;
    const int32_t p2 = i > 1 ? pcm[i-2] : 0;
    const int32_t d = int32_t(pcm[i]) - 2*p1 + p2;
    return d < 0 ? uint32_t(-d)*2u-1u : uint32_t(d)*2u;
}
inline Plan plan(const int16_t* pcm, bool compress) {
    if (!compress) return {uint16_t(kRawBytes), 0, true};
    uint32_t sum = 0;
    for (size_t i=0; i<kSamples; ++i) sum += residual(pcm,i);
    uint32_t mean = sum / kSamples;
    uint8_t k = 0;
    while (mean > 1 && k < 16) { mean >>= 1; ++k; }
    size_t bits = 0;
    for (size_t i=0; i<kSamples; ++i) bits += (residual(pcm,i)>>k) + 1u + k;
    const size_t bytes = (bits+7)/8;
    return bytes < kRawBytes ? Plan{uint16_t(bytes),k,false}
                            : Plan{uint16_t(kRawBytes),0,true};
}
inline void encode(const int16_t* pcm, Plan p, uint8_t* out) {
    if (p.raw) { std::memcpy(out,pcm,kRawBytes); return; }
    std::memset(out,0,p.bytes);
    size_t bit = 0;
    for (size_t i=0; i<kSamples; ++i) {
        const uint32_t u = residual(pcm,i);
        bit += u >> p.k; // unary zeros are already clear
        out[bit/8] |= uint8_t(1u << (bit%8)); ++bit;
        for (uint8_t j=0; j<p.k; ++j,++bit)
            out[bit/8] |= uint8_t(((u>>j)&1u) << (bit%8));
    }
}
inline bool decode(const uint8_t* in, Plan p, int16_t* out) {
    if (p.raw) {
        if (p.bytes != kRawBytes) return false;
        std::memcpy(out,in,kRawBytes); return true;
    }
    if (p.k > 16 || p.bytes == 0 || p.bytes >= kRawBytes) return false;
    size_t bit = 0; const size_t limit = size_t(p.bytes)*8;
    int32_t p1 = 0, p2 = 0;
    for (size_t i=0; i<kSamples; ++i) {
        uint32_t q = 0;
        while (bit < limit && !(in[bit/8] & (1u<<(bit%8)))) { ++q; ++bit; }
        if (bit >= limit) return false;
        ++bit;
        if (bit+p.k > limit || q > (262140u >> p.k)) return false;
        uint32_t u = q << p.k;
        for (uint8_t j=0; j<p.k; ++j,++bit)
            u |= uint32_t((in[bit/8]>>(bit%8))&1u) << j;
        if (u > 262140u) return false;
        const int32_t d = (u&1u) ? -int32_t((u+1u)/2u) : int32_t(u/2u);
        const int32_t v = d + 2*p1 - p2;
        if (v < -32768 || v > 32767) return false;
        out[i] = int16_t(v); p2=p1; p1=v;
    }
    return (bit+7)/8 == p.bytes;
}
} // namespace crescendo::queue_codec
