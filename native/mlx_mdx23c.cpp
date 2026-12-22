// Native Apple MLX C++ implementation of MDX23C (ZFTurbo TFC_TDF_net v3) for
// Stemline's pinned DrumSep checkpoint.
//
// The graph follows the validated Python MLX implementation in
// ssmall256/mlx-audio-separator (separator/models/mdxc/tfc_tdf_v3_mlx.py) and
// the original PyTorch models/mdx23c_tfc_tdf_v3.py. Everything between the
// STFT and iSTFT runs through mlx::core on Metal; no Python, PyTorch, ONNX or
// ggml is used at runtime. Converted weights keep the published tensor names,
// with Conv2d/ConvTranspose2d kernels transposed to MLX's OHWI layout.
#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace mlx::core;

namespace {
constexpr int NFFT = 2048;
constexpr int Channels = 2;

struct MdxArch {
    int sampleRate = 44100;
    int hop = 512;
    int dimF = 1024;
    int frames = 256;
    int chunkSamples = 130560; // hop * (frames - 1)
    int overlap = 4;
    int numSubbands = 4;
    int numScales = 5;
    int blocksPerScale = 2;
    int channels = 128;
    int growth = 128;
    int bottleneckFactor = 4;
    int numStems = 6;
    std::vector<std::string> stems = {"kick", "snare", "toms", "hh", "ride", "crash"};
};

struct Weights {
    std::unordered_map<std::string, array> values;
    const array& at(const std::string& name) const {
        auto it = values.find(name);
        if (it == values.end()) throw std::runtime_error("Missing weight: " + name);
        return it->second;
    }
};

std::string stemLabel(const std::string& id) {
    if (id == "kick") return "Kick";
    if (id == "snare") return "Snare";
    if (id == "toms") return "Toms";
    if (id == "hh") return "Hi-Hat";
    if (id == "ride") return "Ride";
    if (id == "crash") return "Crash";
    return id;
}

// ---------------------------------------------------------------------------
// Core math helpers.
// ---------------------------------------------------------------------------
array gelu(const array& x) {
    return multiply(multiply(array(0.5f, float32), x),
                    add(array(1.0f, float32),
                        erf(multiply(x, array(0.7071067811865475f, float32)))));
}

array linear(const array& x, const array& weight) {
    return matmul(x, transpose(weight));
}

// PyTorch InstanceNorm2d(affine=True) on MLX's NHWC layout. Normalization is
// over the two spatial axes for each sample and channel; eps matches PyTorch.
array instanceNorm(const array& x, const array& gamma, const array& beta, float eps = 1e-5f) {
    auto mean = mlx::core::mean(x, std::vector<int>{1, 2}, true);
    auto centered = subtract(x, mean);
    auto variance = mlx::core::mean(square(centered), std::vector<int>{1, 2}, true);
    auto normalized = multiply(centered, rsqrt(add(variance, array(eps, float32))));
    return add(multiply(normalized, gamma), beta);
}

array normAct(const array& x, const Weights& w, const std::string& prefix) {
    return gelu(instanceNorm(x, w.at(prefix + ".weight"), w.at(prefix + ".bias")));
}

array convLayer(const array& x, const array& weight, int stride, int padding) {
    return conv2d(x, weight, std::pair<int, int>{stride, stride}, std::pair<int, int>{padding, padding});
}

array convTransposeLayer(const array& x, const array& weight, int stride) {
    return conv_transpose2d(x, weight, std::pair<int, int>{stride, stride}, std::pair<int, int>{0, 0});
}

std::pair<array, array> cropSpatial(const array& a, const array& b) {
    const int h = std::min(a.shape(1), b.shape(1));
    const int w = std::min(a.shape(2), b.shape(2));
    Shape start(a.ndim(), 0), stop(a.shape().begin(), a.shape().end()), strides(a.ndim(), 1);
    start[1] = 0; start[2] = 0;
    stop[1] = h; stop[2] = w;
    auto first = slice(a, start, stop, strides);
    Shape startB(b.ndim(), 0), stopB(b.shape().begin(), b.shape().end()), stridesB(b.ndim(), 1);
    stopB[1] = h; stopB[2] = w;
    auto second = slice(b, startB, stopB, stridesB);
    return {first, second};
}

// ---------------------------------------------------------------------------
// TFC-TDF blocks (NHWC: [B, time frames, frequency bins, channels]).
// ---------------------------------------------------------------------------
array tfcTdfBlock(const array& input, const Weights& w, const std::string& p) {
    auto shortcut = convLayer(input, w.at(p + ".shortcut.weight"), 1, 0);

    auto y = normAct(input, w, p + ".tfc1.0");
    y = convLayer(y, w.at(p + ".tfc1.2.weight"), 1, 1);
    eval(y);

    // Frequency-axis bottleneck (TDF) is a two-layer linear MLP.
    auto tdf = normAct(y, w, p + ".tdf.0");
    tdf = transpose(tdf, {0, 1, 3, 2}); // [B, T, C, F]
    tdf = linear(tdf, w.at(p + ".tdf.2.weight"));
    tdf = transpose(tdf, {0, 1, 3, 2}); // [B, T, F', C]
    tdf = normAct(tdf, w, p + ".tdf.3");
    tdf = transpose(tdf, {0, 1, 3, 2});
    tdf = linear(tdf, w.at(p + ".tdf.5.weight"));
    tdf = transpose(tdf, {0, 1, 3, 2}); // [B, T, F, C]
    y = add(y, tdf);
    eval(y);

    y = normAct(y, w, p + ".tfc2.0");
    y = convLayer(y, w.at(p + ".tfc2.2.weight"), 1, 1);
    auto out = add(y, shortcut);
    eval(out);
    return out;
}

array tfcTdfStack(const array& input, const Weights& w, const std::string& prefix, const MdxArch& arch) {
    auto x = input;
    for (int block = 0; block < arch.blocksPerScale; ++block)
        x = tfcTdfBlock(x, w, prefix + ".blocks." + std::to_string(block));
    return x;
}

// ---------------------------------------------------------------------------
// Periodic Hann STFT / overlap-add iSTFT matching torch.stft/istft with
// center=True, reflect padding, normalized=False and return_complex=True.
// ---------------------------------------------------------------------------
array hannWindow(int n) {
    auto k = arange(0, n, float32);
    auto angle = multiply(multiply(array(2.0f * 3.14159265358979323846f, float32), k), array(1.0f / float(n), float32));
    return multiply(array(0.5f, float32), subtract(array(1.0f, float32), cos(angle)));
}

array stft(const array& x, int hop) { // x: [rows, T] -> real/imag [rows, F, frames, 2]
    const int B = x.shape(0), T = x.shape(1), pad = NFFT / 2;
    auto left = flip(slice(x, {0, 1}, {B, pad + 1}, {1, 1}), std::vector<int>{1});
    auto right = flip(slice(x, {0, T - pad - 1}, {B, T - 1}, {1, 1}), std::vector<int>{1});
    auto padded = concatenate({left, x, right}, 1);
    const int frames = 1 + (padded.shape(1) - NFFT) / hop;
    auto window = hannWindow(NFFT);
    auto cols = reshape(arange(0, NFFT, 1), {1, NFFT});
    auto rows = multiply(reshape(arange(0, frames, 1), {frames, 1}), array(hop, int32));
    auto indices = add(rows, cols);
    auto framed = take(padded, indices, 1);
    auto windowed = multiply(framed, window);
    auto spec = fft::rfft(windowed, NFFT, -1);
    auto out = stack({real(spec), imag(spec)}, -1);
    return transpose(out, {0, 2, 1, 3});
}

array istft(const array& specIn, int hop, int length) { // [rows, F, frames, 2]
    const int B = specIn.shape(0), frames = specIn.shape(2);
    const int F = specIn.shape(1);
    auto re = reshape(astype(slice(specIn, {0, 0, 0, 0}, {B, F, frames, 1}, {1, 1, 1, 1}), complex64), {B, F, frames});
    auto im = reshape(astype(slice(specIn, {0, 0, 0, 1}, {B, F, frames, 2}, {1, 1, 1, 1}), complex64), {B, F, frames});
    auto imaginaryUnit = array(complex64_t(0.0f, 1.0f));
    auto spec = add(re, multiply(im, imaginaryUnit));
    spec = transpose(spec, {0, 2, 1});
    auto framesAll = slice(fft::irfft(spec, NFFT, -1), {0, 0, 0}, {B, frames, NFFT}, {1, 1, 1});
    auto window = hannWindow(NFFT);
    auto windowed = multiply(framesAll, window);
    const int total = (frames - 1) * hop + NFFT;
    array out = zeros({B, total}, float32);
    array windowSum = zeros({total}, float32);
    auto wsq = square(window);
    const int K = (NFFT + hop - 1) / hop;
    const int step = K * hop, gap = step - NFFT;
    for (int k = 0; k < K; ++k) {
        auto kf = slice(windowed, {0, k, 0}, {B, frames, NFFT}, {1, K, 1});
        const int numK = kf.shape(1);
        if (numK <= 0) continue;
        if (gap > 0) kf = pad(kf, {2}, Shape{0}, Shape{gap});
        auto ksig = reshape(kf, {B, numK * step});
        const int kstart = k * hop;
        int kend = kstart + numK * step;
        if (kend > total) {
            ksig = slice(ksig, {0, 0}, {B, total - kstart}, {1, 1});
            kend = total;
        }
        const int right = total - kend;
        if (right >= 0) out = add(out, pad(ksig, {1}, Shape{kstart}, Shape{right}));
        auto kw = wsq;
        if (gap > 0) kw = pad(kw, {0}, Shape{0}, Shape{gap});
        auto kwp = reshape(repeat(expand_dims(kw, 0), numK, 0), {-1});
        if (kstart + numK * step > total) kwp = slice(kwp, {0}, {total - kstart}, {1});
        const int wright = total - (kstart + kwp.shape(0));
        if (wright >= 0) windowSum = add(windowSum, pad(kwp, {0}, Shape{kstart}, Shape{wright}));
    }
    auto denom = maximum(windowSum, array(1e-7f, float32));
    auto recon = divide(out, expand_dims(denom, 0));
    return slice(recon, {0, NFFT / 2}, {B, NFFT / 2 + length}, {1, 1});
}

// MDX STFT wrapper: [B, 2, T] -> [B, 4, dim_f, frames] with channel order
// [left real, left imag, right real, right imag].
array mdxStft(const array& audio, const MdxArch& arch) {
    const int B = audio.shape(0), T = audio.shape(2);
    auto flat = reshape(audio, {B * Channels, T});
    auto spec = stft(flat, arch.hop); // [B*2, 1025, frames, 2]
    const int frames = spec.shape(2);
    auto truncated = slice(spec, {0, 0, 0, 0}, {B * Channels, arch.dimF, frames, 2}, {1, 1, 1, 1});
    auto interleaved = reshape(transpose(truncated, {0, 3, 1, 2}), {B, Channels, 2, arch.dimF, frames});
    return reshape(interleaved, {B, Channels * 2, arch.dimF, frames});
}

// Inverse wrapper: [B, stems, 4, dim_f, frames] -> [B, stems, 2, T].
array mdxIstft(const array& spec, const MdxArch& arch, int length) {
    const int B = spec.shape(0), stems = spec.shape(1);
    const int fullF = NFFT / 2 + 1;
    array padded = spec;
    if (arch.dimF < fullF) {
        auto zerosHigh = zeros({B, stems, 4, fullF - arch.dimF, arch.frames}, spec.dtype());
        padded = concatenate({spec, zerosHigh}, 3);
    }
    // [B, stems, 4, F, T] -> [B, stems, 2 channels, 2 real/imag, F, T]
    auto unpacked = reshape(padded, {B, stems, Channels, 2, fullF, arch.frames});
    auto ordered = transpose(unpacked, {0, 1, 2, 4, 5, 3}); // [B, stems, channels, F, T, 2]
    auto rows = reshape(ordered, {B * stems * Channels, fullF, arch.frames, 2});
    auto audio = istft(rows, arch.hop, length); // [B*stems*2, length]
    return reshape(audio, {B, stems, Channels, length});
}

// Complete TFC_TDF_net v3 forward for one 130,560-sample chunk.
array runMdx23c(const Weights& w, const MdxArch& arch, const array& audio) {
    const int B = audio.shape(0);
    if (audio.ndim() != 3 || audio.shape(1) != Channels || audio.shape(2) != arch.chunkSamples)
        throw std::runtime_error("MDX23C expects audio shaped [B, 2, 130560]");
    auto x = mdxStft(audio, arch); // [B, 4, 1024, 256]
    eval(x);

    // Channel-as-complex -> channel-with-subbands: [B, 4, 1024, 256] -> [B, 16, 256, 256]
    const int sub = arch.numSubbands;
    auto folded = reshape(x, {B, 4, sub, arch.dimF / sub, arch.frames});
    auto mix = reshape(folded, {B, 4 * sub, arch.dimF / sub, arch.frames});
    auto mixNhwc = transpose(mix, {0, 2, 3, 1}); // [B, F'=256, T=256, C'=16]
    eval(mixNhwc);

    auto first = convLayer(mixNhwc, w.at("first_conv.weight"), 1, 0); // [B, 256, 256, 128]
    auto firstConvOut = first;
    eval(first);

    // Encoder operates on NHWC with H = time frames, W = frequency subbands.
    x = transpose(first, {0, 2, 1, 3}); // [B, T=256, F'=256, 128]
    int channels = arch.channels;
    int freqBins = arch.dimF / sub;
    std::vector<array> encoderOutputs;
    for (int scale = 0; scale < arch.numScales; ++scale) {
        x = tfcTdfStack(x, w, "encoder_blocks." + std::to_string(scale) + ".tfc_tdf", arch);
        eval(x);
        encoderOutputs.push_back(x);
        const std::string down = "encoder_blocks." + std::to_string(scale) + ".downscale.conv";
        auto h = normAct(x, w, down + ".0");
        x = convLayer(h, w.at(down + ".2.weight"), 2, 0);
        eval(x);
        channels += arch.growth;
        freqBins /= 2;
        if (x.shape(3) != channels || x.shape(2) != freqBins)
            throw std::runtime_error("MDX23C encoder shape mismatch");
    }

    x = tfcTdfStack(x, w, "bottleneck_block", arch);
    eval(x);

    for (int scale = 0; scale < arch.numScales; ++scale) {
        const std::string up = "decoder_blocks." + std::to_string(scale) + ".upscale.conv";
        auto h = normAct(x, w, up + ".0");
        x = convTransposeLayer(h, w.at(up + ".2.weight"), 2);
        eval(x);
        channels -= arch.growth;
        freqBins *= 2;
        if (x.shape(3) != channels || x.shape(2) != freqBins)
            throw std::runtime_error("MDX23C decoder upscale shape mismatch");
        auto skip = encoderOutputs.back();
        encoderOutputs.pop_back();
        auto cropped = cropSpatial(x, skip);
        x = concatenate({cropped.first, cropped.second}, 3);
        x = tfcTdfStack(x, w, "decoder_blocks." + std::to_string(scale) + ".tfc_tdf", arch);
        eval(x);
    }

    x = transpose(x, {0, 2, 1, 3}); // back to [B, F'=256, T=256, 128]
    auto matched = cropSpatial(x, firstConvOut);
    x = multiply(matched.first, matched.second); // artifact-reduction multiply
    eval(x);
    auto joined = cropSpatial(x, mixNhwc);
    x = concatenate({joined.second, joined.first}, 3); // [mix, x]
    eval(x);
    x = convLayer(x, w.at("final_conv.0.weight"), 1, 0);
    x = gelu(x);
    x = convLayer(x, w.at("final_conv.2.weight"), 1, 0);
    eval(x);

    // [B, F'=256, T=256, 96] -> [B, 96, F', T] -> [B, 6, 4, 1024, 256]
    x = transpose(x, {0, 3, 1, 2});
    auto unfolded = reshape(x, {B, (arch.numStems * 4) / sub, sub, arch.dimF, arch.frames});
    auto stems = reshape(unfolded, {B, arch.numStems, 4, arch.dimF, arch.frames});
    eval(stems);
    auto audioOut = mdxIstft(stems, arch, arch.chunkSamples);
    eval(audioOut);
    return audioOut; // [B, 6, 2, chunk]
}

using MdxPreview = std::function<void(const std::vector<std::vector<float>>&, int, int)>;

// Complete DrumSep separation over an arbitrary stereo clip at model rate.
// Mirrors ZFTurbo's generic demix with num_overlap=4: reflected clip borders,
// quarter-chunk steps, linear tenth-chunk fades, first chunk without fade-in,
// last chunk without fade-out, reflect/zero short-chunk padding, then trim.
// Returns [numStems, 2, length] in config order.
std::vector<float> separateMdx23c(const Weights& w, const MdxArch& arch, const std::vector<float>& input, int length,
                                  const MdxPreview& preview = {}) {
    const int stems = arch.numStems;
    const int chunk = arch.chunkSamples;
    const int overlap = arch.overlap > 0 ? arch.overlap : 4;
    const int step = chunk / overlap;
    const int fade = chunk / 10;
    int border = chunk - step;
    std::vector<float> padded;
    const float* source = input.data();
    int total = length;
    if (length > 2 * border && border > 0) {
        total = length + 2 * border;
        padded.resize(static_cast<size_t>(Channels) * total);
        for (int c = 0; c < Channels; ++c) {
            auto* dst = padded.data() + static_cast<size_t>(c) * total;
            const auto* src = input.data() + static_cast<size_t>(c) * length;
            for (int i = 0; i < total; ++i) {
                int j = i - border;
                if (j < 0) j = -j;
                if (j >= length) j = 2 * (length - 1) - j;
                dst[i] = src[j];
            }
        }
        source = padded.data();
    } else {
        border = 0;
    }
    std::vector<float> result(static_cast<size_t>(stems) * Channels * total, 0.0f);
    std::vector<float> counter(static_cast<size_t>(Channels) * total, 0.0f);
    std::vector<float> baseWindow(static_cast<size_t>(chunk), 1.0f);
    for (int k = 0; k < fade; ++k) {
        const float value = static_cast<float>(k) / static_cast<float>(fade - 1);
        baseWindow[static_cast<size_t>(k)] = value;
        baseWindow[static_cast<size_t>(chunk - 1 - k)] = value;
    }
    int i = 0, chunkIndex = 0;
    while (i < total) {
        const int chunkLen = std::min(chunk, total - i);
        std::vector<float> part(static_cast<size_t>(Channels) * chunk, 0.0f);
        for (int c = 0; c < Channels; ++c) {
            const float* src = source + static_cast<size_t>(c) * total + i;
            auto* dst = part.data() + static_cast<size_t>(c) * chunk;
            std::copy(src, src + chunkLen, dst);
            if (chunkLen < chunk) {
                const int pad = chunk - chunkLen;
                if (chunkLen > chunk / 2) {
                    for (int k = 0; k < pad; ++k) dst[chunkLen + k] = dst[chunkLen - 2 - k];
                }
            }
        }
        auto chunkArray = array(part.data(), {1, Channels, chunk}, float32, [](void*) {});
        auto output = runMdx23c(w, arch, chunkArray);
        eval(output);
        auto host = contiguous(astype(output, float32));
        eval(host);
        const float* out = host.data<float>();

        std::vector<float> window = baseWindow;
        if (i == 0) {
            std::fill(window.begin(), window.begin() + fade, 1.0f);
        } else if (i + step >= total) {
            std::fill(window.begin() + (chunk - fade), window.end(), 1.0f);
        }
        for (int s = 0; s < stems; ++s) {
            for (int c = 0; c < Channels; ++c) {
                auto* dst = result.data() + (static_cast<size_t>(s) * Channels + c) * total + i;
                const float* src = out + (static_cast<size_t>(s) * Channels + c) * chunk;
                auto* cnt = counter.data() + static_cast<size_t>(c) * total + i;
                for (int k = 0; k < chunkLen; ++k) {
                    const float weight = window[static_cast<size_t>(k)];
                    dst[k] += src[k] * weight;
                    if (s == 0) cnt[k] += weight;
                }
            }
        }
        std::cerr << "[native] completed chunk " << chunkIndex++ << " at " << i << "\n";
        if (preview) {
            const int coveredEnd = std::min(i + chunk, total);
            const int covered = std::max(0, std::min(length, coveredEnd - border));
            if (covered > 0) {
                std::vector<std::vector<float>> partial(static_cast<size_t>(stems),
                                                        std::vector<float>(static_cast<size_t>(Channels) * covered, 0.0f));
                for (int s = 0; s < stems; ++s) {
                    for (int c = 0; c < Channels; ++c) {
                        for (int k = 0; k < covered; ++k) {
                            const size_t pos = static_cast<size_t>(c) * total + border + k;
                            const float wgt = counter[pos];
                            if (wgt > 1e-8f)
                                partial[static_cast<size_t>(s)][static_cast<size_t>(c) * covered + k] =
                                    result[(static_cast<size_t>(s) * Channels + c) * total + border + k] / wgt;
                        }
                    }
                }
                preview(partial, covered, length);
            }
        }
        i += step;
    }
    std::vector<float> finals(static_cast<size_t>(stems) * Channels * length, 0.0f);
    for (int s = 0; s < stems; ++s) {
        for (int c = 0; c < Channels; ++c) {
            for (int k = 0; k < length; ++k) {
                const float wgt = counter[static_cast<size_t>(c) * total + border + k];
                if (wgt > 1e-8f)
                    finals[(static_cast<size_t>(s) * Channels + c) * length + k] =
                        result[(static_cast<size_t>(s) * Channels + c) * total + border + k] / wgt;
            }
        }
    }
    return finals;
}

// ---------------------------------------------------------------------------
// Waveform envelopes and WAV I/O (same protocol as the other native helpers).
// ---------------------------------------------------------------------------
std::string base64(const std::vector<int8_t>& bytes) {
    static const char* table = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (size_t i = 0; i < bytes.size(); i += 3) {
        uint32_t v = uint32_t(uint8_t(bytes[i])) << 16;
        if (i + 1 < bytes.size()) v |= uint32_t(uint8_t(bytes[i + 1])) << 8;
        if (i + 2 < bytes.size()) v |= uint8_t(bytes[i + 2]);
        out += table[(v >> 18) & 63];
        out += table[(v >> 12) & 63];
        out += i + 1 < bytes.size() ? table[(v >> 6) & 63] : '=';
        out += i + 2 < bytes.size() ? table[v & 63] : '=';
    }
    return out;
}

std::string encodeWaveformLane(const std::vector<float>& planar, int covered, int total) {
    constexpr int bins = 480;
    std::vector<int8_t> encoded(bins * 2, 0);
    float peak = 0.0f;
    float mins[bins], maxs[bins];
    // Source lanes are planar over `total` frames, while live partial lanes
    // are planar over `covered` frames. Use the actual allocation stride.
    const int stride = int(planar.size() / Channels);
    for (int b = 0; b < bins; ++b) {
        const int start = int(int64_t(b) * total / bins);
        const int stop = std::min(total, int(int64_t(b + 1) * total / bins));
        float lo = 0.0f, hi = 0.0f;
        if (stop <= covered && stop > start) {
            lo = planar[static_cast<size_t>(start)]; hi = lo;
            for (int c = 0; c < Channels; ++c)
                for (int k = start; k < stop; ++k) {
                    const float v = planar[static_cast<size_t>(c) * stride + k];
                    lo = std::min(lo, v); hi = std::max(hi, v);
                }
        }
        mins[b] = lo; maxs[b] = hi;
        peak = std::max(peak, std::max(std::abs(lo), std::abs(hi)));
    }
    const float scale = peak > 1e-12f ? peak : 1.0f;
    for (int b = 0; b < bins; ++b) {
        encoded[static_cast<size_t>(2 * b)] = static_cast<int8_t>(std::lrint(std::max(-1.0f, std::min(1.0f, mins[b] / scale)) * 127.0f));
        encoded[static_cast<size_t>(2 * b + 1)] = static_cast<int8_t>(std::lrint(std::max(-1.0f, std::min(1.0f, maxs[b] / scale)) * 127.0f));
    }
    return base64(encoded);
}

void emitWaveformEvent(const char* phase, const std::vector<std::pair<std::string, const std::vector<float>*>>& lanes,
                       int covered, int total) {
    std::cout << "STEMLINE_EVENT {\"type\":\"waveform\",\"workerVersion\":\"0.4.0-native\",\"phase\":\"" << phase
              << "\",\"bins\":480,\"coveredFraction\":" << std::setprecision(5) << (float(covered) / float(std::max(1, total)))
              << ",\"coveredSamples\":" << covered << ",\"totalSamples\":" << total << ",\"lanes\":[";
    for (size_t i = 0; i < lanes.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << "{\"id\":\"" << lanes[i].first << "\",\"data\":\"" << encodeWaveformLane(*lanes[i].second, covered, total) << "\"}";
    }
    std::cout << "]}\n" << std::flush;
}

std::vector<float> readFloatFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open input: " + path);
    auto bytes = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<float> v(bytes / sizeof(float));
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    return v;
}

uint32_t le32(const unsigned char* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

void put16(std::ofstream& f, uint16_t v) { unsigned char b[2] = {uint8_t(v), uint8_t(v >> 8)}; f.write(reinterpret_cast<char*>(b), 2); }
void put32(std::ofstream& f, uint32_t v) { unsigned char b[4] = {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)}; f.write(reinterpret_cast<char*>(b), 4); }

std::vector<float> readWavFloat32(const std::string& path, int& rate, int& frames) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open WAV: " + path);
    const auto size = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<unsigned char> bytes(size);
    f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
    if (size < 44 || std::memcmp(bytes.data(), "RIFF", 4) || std::memcmp(bytes.data() + 8, "WAVE", 4))
        throw std::runtime_error("Not a RIFF/WAVE file");
    int format = 0, channels = 0, bits = 0;
    rate = 0;
    size_t dataOffset = 0, dataBytes = 0;
    for (size_t p = 12; p + 8 <= size;) {
        const uint32_t len = le32(bytes.data() + p + 4);
        if (!std::memcmp(bytes.data() + p, "fmt ", 4) && len >= 16 && p + 8 + len <= size) {
            format = bytes[p + 8] | (bytes[p + 9] << 8);
            channels = bytes[p + 10] | (bytes[p + 11] << 8);
            rate = int(le32(bytes.data() + p + 12));
            bits = bytes[p + 22] | (bytes[p + 23] << 8);
            if (format == 0xfffe && len >= 40)
                format = bytes[p + 32] | (bytes[p + 33] << 8);
        }
        if (!std::memcmp(bytes.data() + p, "data", 4)) {
            dataOffset = p + 8;
            dataBytes = std::min<size_t>(len, size - dataOffset);
        }
        p += 8 + len + (len & 1);
    }
    if (format != 3 || bits != 32 || rate <= 0 || (channels != 1 && channels != 2) || dataOffset == 0)
        throw std::runtime_error("Native helper requires mono/stereo IEEE float32 WAV input");
    frames = int(dataBytes / (sizeof(float) * channels));
    std::vector<float> planar(static_cast<size_t>(2) * frames);
    for (int i = 0; i < frames; ++i) {
        const float l = reinterpret_cast<const float*>(bytes.data() + dataOffset)[i * channels];
        const float r = channels == 2 ? reinterpret_cast<const float*>(bytes.data() + dataOffset)[i * channels + 1] : l;
        planar[i] = l;
        planar[static_cast<size_t>(frames) + i] = r;
    }
    return planar;
}

void writeWavFloat32(const std::string& path, const std::vector<float>& planar, int channels, int rate, int frames) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot create WAV: " + path);
    const uint32_t dataBytes = uint32_t(frames) * channels * 4;
    f.write("RIFF", 4); put32(f, 36 + dataBytes); f.write("WAVEfmt ", 8);
    put32(f, 16); put16(f, 3); put16(f, uint16_t(channels)); put32(f, uint32_t(rate));
    put32(f, uint32_t(rate * channels * 4)); put16(f, uint16_t(channels * 4)); put16(f, 32);
    f.write("data", 4); put32(f, dataBytes);
    for (int i = 0; i < frames; ++i)
        for (int c = 0; c < channels; ++c) {
            const float sample = planar[static_cast<size_t>(c) * frames + i];
            f.write(reinterpret_cast<const char*>(&sample), 4);
        }
}

// Band-limited windowed-sinc resampler (Blackman-Harris, 64 input taps),
// identical to the other native helpers.
std::vector<float> resampleSinc(const std::vector<float>& in, int channels, int length, double srcRate, double dstRate, int outLength) {
    if (std::abs(srcRate - dstRate) < 1e-9) {
        std::vector<float> out(static_cast<size_t>(channels) * outLength, 0.0f);
        std::copy(in.begin(), in.begin() + std::min<size_t>(in.size(), out.size()), out.begin());
        return out;
    }
    constexpr int half = 32;
    const double fc = 0.94 * std::min(1.0, dstRate / srcRate);
    const double ratio = srcRate / dstRate;
    std::vector<float> out(static_cast<size_t>(channels) * outLength, 0.0f);
    for (int n = 0; n < outLength; ++n) {
        const double pos = static_cast<double>(n) * ratio;
        const int base = static_cast<int>(std::floor(pos));
        double weights[2 * half + 1];
        double sum = 0.0;
        for (int k = -half + 1; k <= half; ++k) {
            const double x = pos - (base + k);
            const double a = x / half;
            double h = 0.0;
            if (std::abs(x) < 1e-12) h = 1.0;
            else if (std::abs(a) < 1.0) h = (std::sin(3.14159265358979323846 * fc * x) / (3.14159265358979323846 * fc * x))
                                                   * (0.42 + 0.5 * std::cos(3.14159265358979323846 * a) + 0.08 * std::cos(6.28318530717958647692 * a));
            weights[k + half - 1] = h;
            sum += h;
        }
        for (int c = 0; c < channels; ++c) {
            const float* src = in.data() + static_cast<size_t>(c) * length;
            double v = 0.0;
            for (int k = -half + 1; k <= half; ++k) {
                int idx = base + k < 0 ? 0 : (base + k >= length ? length - 1 : base + k);
                v += static_cast<double>(src[idx]) * weights[k + half - 1];
            }
            out[static_cast<size_t>(c) * outLength + n] = static_cast<float>(v / sum);
        }
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "usage: stemline-mlx-mdx23c --mdx-forward WEIGHTS INPUT.f32 FRAMES OUTPUT.f32\n"
                         "       stemline-mlx-mdx23c --mdx-separate WEIGHTS INPUT.f32 FRAMES OUTPUT.f32\n"
                         "       stemline-mlx-mdx23c --mdx-job WEIGHTS INPUT.wav JOB_DIR TARGET_RATE TARGET_FRAMES MODEL_NAME [MODEL_ID]\n";
            return 2;
        }
        const std::string mode = argv[1];
        MdxArch arch;

        if (mode == "--mdx-forward" && argc == 6) {
            set_default_device(Device(Device::gpu));
            setenv("MLX_METAL_PREWARM", "1", 0);
            auto [map, metadata] = load_safetensors(argv[2]);
            Weights w{std::move(map)};
            const int frames = std::stoi(argv[4]);
            if (frames != arch.chunkSamples) throw std::runtime_error("--mdx-forward expects one 130560-sample chunk");
            auto data = readFloatFile(argv[3]);
            if (static_cast<int>(data.size()) != Channels * frames) throw std::runtime_error("Input size does not match 2 x frames");
            auto raw = array(data.data(), {1, Channels, frames}, float32, [](void*) {});
            auto output = runMdx23c(w, arch, raw);
            eval(output);
            auto host = contiguous(astype(output, float32));
            eval(host);
            std::ofstream out(argv[5], std::ios::binary);
            out.write(reinterpret_cast<const char*>(host.data<float>()), static_cast<std::streamsize>(host.size() * sizeof(float)));
            std::cout << "mdx23c native output: [1," << arch.numStems << ",2," << frames << "] finite=" << std::isfinite(host.data<float>()[0]) << "\n";
            return 0;
        }
        if (mode == "--mdx-separate" && argc == 6) {
            set_default_device(Device(Device::gpu));
            auto [map, metadata] = load_safetensors(argv[2]);
            Weights w{std::move(map)};
            const int frames = std::stoi(argv[4]);
            auto data = readFloatFile(argv[3]);
            if (static_cast<int>(data.size()) != Channels * frames) throw std::runtime_error("Input size does not match 2 x frames");
            for (float sample : data) if (!std::isfinite(sample)) throw std::runtime_error("Input contains non-finite audio");
            auto output = separateMdx23c(w, arch, data, frames);
            std::ofstream out(argv[5], std::ios::binary);
            out.write(reinterpret_cast<const char*>(output.data()), static_cast<std::streamsize>(output.size() * sizeof(float)));
            std::cout << "mdx23c native separated: [" << arch.numStems << "," << Channels << "," << frames << "] chunks complete\n";
            return 0;
        }
        if (mode == "--mdx-job" && (argc == 8 || argc == 9)) {
            const auto jobStart = std::chrono::steady_clock::now();
            set_default_device(Device(Device::gpu));
            const std::filesystem::path jobDir = argv[4];
            const int targetRate = std::stoi(argv[5]);
            const int targetFrames = std::stoi(argv[6]);
            const std::string modelName = argv[7];
            const std::string modelId = argc == 9 ? argv[8] : "mdx23c-drumsep";
            if (modelId != "mdx23c-drumsep")
                throw std::runtime_error("Unsupported MDX23C model id: " + modelId);
            int rate = 0, frames = 0;
            auto input = readWavFloat32(argv[3], rate, frames);
            if (frames <= 0) throw std::runtime_error("Native job input contains no audio frames");
            for (float sample : input) if (!std::isfinite(sample)) throw std::runtime_error("Native job input contains non-finite audio");
            const int sourceRate = rate, sourceFrames = frames;
            const int modelRate = arch.sampleRate;
            if (rate != modelRate) {
                const int modelFrames = std::max(1, int(std::llround(double(frames) * modelRate / double(rate))));
                std::cout << "STEMLINE_EVENT {\"type\":\"progress\",\"workerVersion\":\"0.4.0-native\",\"stage\":\"loading_audio\",\"progress\":0.03,\"message\":\"Converting input to 44.1 kHz\"}\n" << std::flush;
                input = resampleSinc(input, Channels, frames, rate, modelRate, modelFrames);
                frames = modelFrames;
                rate = modelRate;
            }
            auto [map, metadata] = load_safetensors(argv[2]);
            Weights w{std::move(map)};
            std::cout << "STEMLINE_EVENT {\"type\":\"environment\",\"workerVersion\":\"0.4.0-native\",\"platform\":\"macOS\",\"architecture\":\"arm64\",\"device\":\"mlx-metal\",\"mlxVersion\":\"0.33.0\"}\n" << std::flush;
            emitWaveformEvent("source", {{"mix", &input}}, frames, frames);
            const int step = arch.chunkSamples / std::max(1, arch.overlap);
            const int border = arch.chunkSamples - step;
            const int paddedTotal = frames > 2 * border ? frames + 2 * border : frames;
            const int totalChunks = (paddedTotal + step - 1) / step;
            std::cout << "STEMLINE_EVENT {\"type\":\"progress\",\"workerVersion\":\"0.4.0-native\",\"stage\":\"separating\",\"progress\":0.12,\"message\":\"Separating on Metal  /  1 pass\"}\n" << std::flush;
            int completedChunks = 0;
            auto targets = separateMdx23c(w, arch, input, frames, [&](const std::vector<std::vector<float>>& partial, int covered, int total) {
                ++completedChunks;
                std::vector<std::pair<std::string, const std::vector<float>*>> lanes;
                for (size_t s = 0; s < partial.size(); ++s)
                    lanes.emplace_back(arch.stems[s], &partial[s]);
                emitWaveformEvent("partial", lanes, covered, total);
                const double progress = 0.12 + 0.80 * double(completedChunks) / double(std::max(1, totalChunks));
                std::cout << "STEMLINE_EVENT {\"type\":\"progress\",\"workerVersion\":\"0.4.0-native\",\"stage\":\"separating\",\"progress\":" << progress
                          << ",\"message\":\"Separating on Metal  /  chunk " << completedChunks << " of " << totalChunks << "\"}\n" << std::flush;
            });
            std::cout << "STEMLINE_EVENT {\"type\":\"progress\",\"workerVersion\":\"0.4.0-native\",\"stage\":\"postprocessing\",\"progress\":0.92,\"message\":\"Converting stems to project rate\"}\n" << std::flush;
            std::map<std::string, std::vector<float>> finalStems;
            const size_t plane = static_cast<size_t>(Channels) * frames;
            for (int s = 0; s < arch.numStems; ++s) {
                std::vector<float> stem(targets.begin() + static_cast<size_t>(s) * plane,
                                        targets.begin() + static_cast<size_t>(s + 1) * plane);
                finalStems[arch.stems[static_cast<size_t>(s)]] =
                    resampleSinc(stem, Channels, frames, modelRate, targetRate, targetFrames);
            }
            std::filesystem::create_directories(jobDir / "stems");
            for (const auto& id : arch.stems)
                writeWavFloat32((jobDir / "stems" / (id + ".wav")).string(), finalStems.at(id), Channels, targetRate, targetFrames);
            auto peak = [](const std::vector<float>& v) { float p = 0; for (float q : v) p = std::max(p, std::abs(q)); return p; };
            auto escapedJson = [](const std::string& s) { std::string r; for (char c : s) { if (c == '"' || c == '\\') r += '\\'; r += c; } return r; };
            // High-resolution wall time from job start to manifest write, kept
            // in the manifest so fresh and restored results show real elapsed time.
            const double elapsedSeconds = std::chrono::duration<double> (std::chrono::steady_clock::now() - jobStart).count();
            std::ofstream manifest(jobDir / "manifest.json");
            manifest.precision(7);
            manifest << "{\n  \"schema\": 1,\n  \"workerVersion\": \"0.4.0-native\",\n  \"jobId\": \"" << escapedJson(jobDir.filename().string())
                     << "\",\n  \"modelId\": \"" << escapedJson(modelId) << "\",\n  \"modelName\": \"" << escapedJson(modelName)
                     << "\",\n  \"modelType\": \"mdx23c\",\n  \"device\": \"mlx-metal\",\n  \"bigshifts\": 1,\n  \"sampleRate\": " << targetRate
                     << ",\n  \"frameCount\": " << targetFrames << ",\n  \"channels\": 2,\n  \"sourceSampleRate\": " << sourceRate
                     << ",\n  \"sourceFrameCount\": " << sourceFrames << ",\n  \"modelSampleRate\": " << modelRate
                     << ",\n  \"resampledOutput\": " << (targetRate != modelRate ? "true" : "false")
                     << ",\n  \"nativeHelper\": true,\n  \"elapsedSeconds\": " << std::fixed << std::setprecision(6) << elapsedSeconds
                     << std::defaultfloat << std::setprecision(7) << ",\n  \"stems\": [\n";
            for (size_t i = 0; i < arch.stems.size(); ++i) {
                const auto& id = arch.stems[i];
                manifest << "    {\"id\":\"" << id << "\",\"label\":\"" << stemLabel(id) << "\",\"file\":\"stems/" << id
                         << ".wav\",\"peak\":" << peak(finalStems.at(id)) << ",\"frames\":" << targetFrames << "}"
                         << (i + 1 < arch.stems.size() ? "," : "") << "\n";
            }
            manifest << "  ]\n}\n";
            manifest.close();
            for (const auto& id : arch.stems)
                std::cout << "STEMLINE_EVENT {\"type\":\"stem\",\"id\":\"" << id << "\",\"label\":\"" << stemLabel(id)
                          << "\",\"file\":\"stems/" << id << ".wav\",\"peak\":" << peak(finalStems.at(id)) << ",\"frames\":" << targetFrames << "}\n";
            std::cout << "STEMLINE_EVENT {\"type\":\"complete\",\"workerVersion\":\"0.4.0-native\",\"device\":\"mlx-metal\",\"stems\":" << arch.stems.size() << "}\n" << std::flush;
            return 0;
        }
        std::cerr << "Unsupported native helper arguments\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "native-helper error: " << e.what() << "\n";
        return 1;
    }
}
