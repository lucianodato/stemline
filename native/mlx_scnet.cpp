// Native MLX C++ building blocks for SCNet Small: normalized rectangular-window
// STFT/iSTFT and orthogonal FFT feature conversion. No Python/Torch runtime.
#include <mlx/mlx.h>
#include <cmath>
#include <chrono>
#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "htdemucs_mlx.h"

using namespace mlx::core;
namespace {
constexpr int Nfft = 4096, Hop = 1024, Win = 4096;
constexpr int Channels = 2;

array groupNorm1(const array& x, const array* weight, const array* bias, float eps = 1e-5f) {
    const int N = x.shape(0), L = x.shape(1), C = x.shape(2);
    auto h = reshape(x, {N, 1, L * C});
    h = fast::layer_norm(h, std::nullopt, std::nullopt, eps);
    h = reshape(h, {N, L, C});
    if (weight && bias) h = add(multiply(h, *weight), *bias);
    return h;
}

array convBias(const array& x, const array& weight, const array* bias, int stride, int padding, int groups) {
    auto y = conv1d(x, weight, stride, padding, 1, groups);
    return bias ? add(y, *bias) : y;
}

array geluScnet(const array& x) {
    return multiply(multiply(x, array(0.5f, float32)),
                    add(array(1.0f, float32), erf(multiply(x, array(0.7071067811865475f, float32)))));
}

// SCNet residual convolution module: x is [N,L,C] channels-last; weights
// match the converted safetensors keys.
array scnetConvModule(const array& x, const std::unordered_map<std::string, array>& w,
                      const std::string& prefix, int depth, int channels) {
    auto at = [&](const std::string& k) -> const array& {
        auto it = w.find(k); if (it == w.end()) throw std::runtime_error("missing weight " + k); return it->second;
    };
    const int hidden = channels / 4;
    auto h = x;
    for (int layer = 0; layer < depth; ++layer) {
        const std::string p = prefix + "layers." + std::to_string(layer) + ".";
        auto z = groupNorm1(h, &at(p + "norm1.weight"), &at(p + "norm1.bias"));
        z = convBias(z, at(p + "conv1.weight"), &at(p + "conv1.bias"), 1, 1, 1);
        const int N = z.shape(0), L = z.shape(1), C2 = z.shape(2), half = C2 / 2;
        auto a = slice(z, {0,0,0}, {N,L,half}, {1,1,1});
        auto b = slice(z, {0,0,half}, {N,L,C2}, {1,1,1});
        z = multiply(a, sigmoid(b));
        z = convBias(z, at(p + "conv2.weight"), &at(p + "conv2.bias"), 1, 1, hidden);
        z = groupNorm1(z, &at(p + "norm2.weight"), &at(p + "norm2.bias"));
        z = multiply(z, sigmoid(z));
        z = convBias(z, at(p + "conv3.weight"), &at(p + "conv3.bias"), 1, 0, 1);
        h = add(h, z);
    }
    return h;
}

struct SDBlockResult { array output, skip; std::vector<int> lengths, originalLengths; };
SDBlockResult scnetEncoderBlock(const array& x, const std::unordered_map<std::string, array>& w, int block);

// One direction of an MLX LSTM over a full [N,L,D] sequence.
array lstmForward(const array& x, const array& wx, const array& wh, const array& bias) {
    const int N = x.shape(0), L = x.shape(1), gates = wx.shape(0), H = gates / 4;
    auto projected = add(matmul(x, transpose(wx)), bias); // [N,L,4H]
    auto hidden = zeros({N,H}, float32);
    auto cell = zeros({N,H}, float32);
    std::vector<array> outputs;
    outputs.reserve(L);
    for (int t = 0; t < L; ++t) {
        auto gatesAt = add(reshape(slice(projected, {0,t,0}, {N,t+1,gates}, {1,1,1}), {N,gates}),
                           matmul(hidden, transpose(wh)));
        auto i = sigmoid(slice(gatesAt, {0,0}, {N,H}, {1,1}));
        auto f = sigmoid(slice(gatesAt, {0,H}, {N,2*H}, {1,1}));
        auto g = tanh(slice(gatesAt, {0,2*H}, {N,3*H}, {1,1}));
        auto o = sigmoid(slice(gatesAt, {0,3*H}, {N,4*H}, {1,1}));
        cell = add(multiply(f, cell), multiply(i, g));
        hidden = multiply(o, tanh(cell));
        outputs.push_back(hidden);
    }
    return stack(outputs, 1);
}

array biLstm(const array& x, const std::unordered_map<std::string, array>& w, const std::string& prefix) {
    auto forward = lstmForward(x, w.at(prefix+".fwd.Wx"), w.at(prefix+".fwd.Wh"), w.at(prefix+".fwd.bias"));
    auto backward = flip(lstmForward(flip(x, {1}), w.at(prefix+".bwd.Wx"), w.at(prefix+".bwd.Wh"), w.at(prefix+".bwd.bias")), {1});
    return concatenate({forward, backward}, -1);
}

array linearBias(const array& x, const array& weight, const array& bias) {
    return add(matmul(x, transpose(weight)), bias);
}

// One dual-path RNN layer (frequency then time path).
array scnetDualPath(const array& input, const std::unordered_map<std::string, array>& w, int layer) {
    const std::string p = "separation_net.dp_modules." + std::to_string(layer) + ".";
    const int B = input.shape(0), Fr = input.shape(1), T = input.shape(2), C = input.shape(3);
    auto normalized = [&](const array& x, const std::string& key) {
        return reshape(groupNorm1(reshape(x, {B,Fr*T,C}), &w.at(key+".weight"), &w.at(key+".bias")), {B,Fr,T,C});
    };
    auto orig = input;
    auto h = normalized(input, p+"norm_freq");
    h = reshape(transpose(h, {0,2,1,3}), {B*T,Fr,C});
    h = biLstm(h, w, p+"lstm_freq");
    h = linearBias(h, w.at(p+"linear_freq.weight"), w.at(p+"linear_freq.bias"));
    h = transpose(reshape(h, {B,T,Fr,C}), {0,2,1,3});
    auto x = add(orig, h);
    orig = x;
    h = normalized(x, p+"norm_time");
    h = reshape(h, {B*Fr,T,C});
    h = biLstm(h, w, p+"lstm_time");
    h = linearBias(h, w.at(p+"linear_time.weight"), w.at(p+"linear_time.bias"));
    h = reshape(h, {B,Fr,T,C});
    return add(orig, h);
}

array featureConversion(const array& x, bool inverse);
array stftScnet(const array& x);
array istftScnet(const array& specIn, int length);

// Complete six-layer SeparationNetMLX: alternating dual-path blocks and
// orthogonal FFT feature conversions.
array scnetSeparationNet(const array& input, const std::unordered_map<std::string, array>& w) {
    auto h = input;
    for (int layer = 0; layer < 6; ++layer) {
        h = scnetDualPath(h, w, layer);
        h = featureConversion(h, layer % 2 == 1);
    }
    return h;
}

array scnetDecoderBlock(const array& input, const array& skip, const std::vector<int>& lengths,
                        const std::vector<int>& originals, const std::unordered_map<std::string, array>& w, int d) {
    const std::string p = "decoder." + std::to_string(d) + ".";
    auto fused = add(conv2d(concatenate({add(input, skip), add(input, skip)}, -1),
                            w.at(p+"0.conv.weight"), {1,1}, {1,1}, {1,1}, 1), w.at(p+"0.conv.bias"));
    const int C2 = fused.shape(3), half = C2 / 2;
    auto x = multiply(slice(fused, {0,0,0,0}, {fused.shape(0),fused.shape(1),fused.shape(2),half}, {1,1,1,1}),
                 sigmoid(slice(fused, {0,0,0,half}, {fused.shape(0),fused.shape(1),fused.shape(2),C2}, {1,1,1,1})));
    const int strides[3] = {1,4,16};
    std::vector<array> bands;
    int start = 0;
    for (int bi = 0; bi < 3; ++bi) {
        auto sub = slice(x, {0,start,0,0}, {x.shape(0),start+lengths[bi],x.shape(2),x.shape(3)}, {1,1,1,1});
        auto up = add(conv_transpose2d(sub, w.at(p+"1.convtrs."+std::to_string(bi)+".weight"), {strides[bi],1}),
                      w.at(p+"1.convtrs."+std::to_string(bi)+".bias"));
        const int current = up.shape(1), dist = std::abs(originals[bi]-current)/2;
        bands.push_back(slice(up, {0,dist,0,0}, {up.shape(0),dist+originals[bi],up.shape(2),up.shape(3)}, {1,1,1,1}));
        start += lengths[bi];
    }
    return concatenate(bands, 1);
}

array scnetForward(const array& audio, const std::unordered_map<std::string, array>& w) {
    const int B = audio.shape(0), channels = audio.shape(1), originalFrames = audio.shape(2), hop = 1024;
    int padding = hop - originalFrames % hop;
    if (((originalFrames + padding) / hop) % 2 == 0) padding += hop;
    auto padded = pad(audio, {2}, Shape{0}, Shape{padding});
    const int L = padded.shape(2);
    auto flat = reshape(padded, {B*channels,L});
    auto spec = stftScnet(flat); // [B*C,F,frames,2]
    const int Fr = spec.shape(1), T = spec.shape(2);
    auto x = reshape(spec, {B,channels,Fr,T,2});
    x = reshape(transpose(x, {0,2,3,1,4}), {B,Fr,T,channels*2});
    std::vector<array> skips;
    std::vector<std::vector<int>> lengths, originals;
    auto h = x;
    for (int block = 0; block < 3; ++block) {
        auto result = scnetEncoderBlock(h, w, block);
        skips.push_back(result.skip); lengths.push_back(result.lengths); originals.push_back(result.originalLengths);
        h = result.output;
    }
    h = scnetSeparationNet(h, w);
    for (int d = 0; d < 3; ++d) {
        int block = 2-d;
        h = scnetDecoderBlock(h, skips[block], lengths[block], originals[block], w, d);
    }
    constexpr int sources = 4, S = 2;
    h = reshape(h, {B,Fr,T,sources,S,2});
    h = transpose(h, {0,3,4,1,2,5});
    h = reshape(h, {B*sources*S,Fr,T,2});
    auto recon = istftScnet(h, L);
    recon = reshape(recon, {B,sources,S,L});
    return slice(recon, {0,0,0,0}, {B,sources,S,L-padding}, {1,1,1,1});
}

array conv2dBias(const array& x, const array& w, const array* b, int padding) {
    auto y = conv2d(x, w, {1,1}, {padding,padding}, {1,1}, 1);
    return b ? add(y, *b) : y;
}

// SCNet encoder block: sparse-band Conv2d downsampling, per-band residual
// convolution modules + GELU, then the dense 3x3 global convolution.
SDBlockResult scnetEncoderBlock(const array& x, const std::unordered_map<std::string, array>& w, int block) {
    auto at = [&](const std::string& k) -> const array& {
        auto it = w.find(k); if (it == w.end()) throw std::runtime_error("missing weight " + k); return it->second;
    };
    const int B = x.shape(0), Fr = x.shape(1), T = x.shape(2), Cin = x.shape(3);
    const int stride[3] = {1,4,16}, kernel[3] = {3,4,16}, depths[3] = {3,2,1};
    const int edge[4] = {0, int(std::ceil(Fr * 0.175)), int(std::ceil(Fr * 0.567)), Fr};
    const std::string blockPrefix = "encoder." + std::to_string(block);
    const int router = at(blockPrefix + ".SDlayer.convs.0.weight").shape(0);
    std::vector<array> bands;
    SDBlockResult result{zeros({1}, float32), zeros({1}, float32), {}, {}};
    for (int bi = 0; bi < 3; ++bi) {
        const std::string p = blockPrefix + ".SDlayer.convs." + std::to_string(bi);
        const int start = edge[bi], end = edge[bi+1], len = end-start;
        result.originalLengths.push_back(len);
        auto part = slice(x, {0,start,0,0}, {B,end,T,Cin}, {1,1,1,1});
        int totalPad = stride[bi] == 1 ? kernel[bi]-stride[bi] : (stride[bi] - len % stride[bi]) % stride[bi];
        int pl = totalPad/2, pr = totalPad-pl;
        if (pl || pr) part = pad(part, {1}, Shape{pl}, Shape{pr});
        part = add(conv2d(part, at(p+".weight"), {stride[bi],1}, {0,0}, {1,1}, 1), at(p+".bias"));
        int fb = part.shape(1);
        auto h = reshape(part, {B*fb,T,router});
        h = geluScnet(scnetConvModule(h, w, blockPrefix + ".conv_modules."+std::to_string(bi)+".", depths[bi], router));
        bands.push_back(reshape(h, {B,fb,T,router}));
        result.lengths.push_back(fb);
    }
    result.skip = concatenate(bands, 1);
    result.output = conv2dBias(result.skip, at(blockPrefix + ".globalconv.weight"), &at(blockPrefix + ".globalconv.bias"), 1);
    return result;
}

array stftScnet(const array& x) { // [B,T] -> [B,F,frames,2]
    const int B = x.shape(0), T = x.shape(1), pad = Nfft / 2;
    auto left = flip(slice(x, {0,1}, {B,pad+1}, {1,1}), std::vector<int>{1});
    auto right = flip(slice(x, {0,T-pad-1}, {B,T-1}, {1,1}), std::vector<int>{1});
    auto padded = concatenate({left, x, right}, 1);
    const int frames = 1 + (padded.shape(1) - Win) / Hop;
    auto rows = multiply(reshape(arange(0, frames, 1), {frames,1}), array(Hop, int32));
    auto indices = add(rows, reshape(arange(0, Win, 1), {1,Win}));
    auto framed = take(padded, indices, 1);
    auto spec = divide(fft::rfft(framed, Nfft, -1), array(std::sqrt(float(Nfft)), float32));
    return transpose(stack({real(spec), imag(spec)}, -1), {0,2,1,3});
}

array istftScnet(const array& specIn, int length) {
    const int B = specIn.shape(0), F = specIn.shape(1), frames = specIn.shape(2);
    auto re = reshape(astype(slice(specIn, {0,0,0,0}, {B,F,frames,1}, {1,1,1,1}), complex64), {B,F,frames});
    auto im = reshape(astype(slice(specIn, {0,0,0,1}, {B,F,frames,2}, {1,1,1,1}), complex64), {B,F,frames});
    auto c = add(re, multiply(im, array(complex64_t(0.0f, 1.0f))));
    c = transpose(multiply(c, array(std::sqrt(float(Nfft)), complex64)), {0,2,1});
    auto all = fft::irfft(c, Nfft, -1); // full win == nfft
    const int total = (frames - 1) * Hop + Win;
    array out = zeros({B,total}, float32);
    array weight = zeros({total}, float32);
    constexpr int K = (Win + Hop - 1) / Hop; // 4
    constexpr int step = K * Hop; // 4096, gap 0
    for (int k = 0; k < K; ++k) {
        auto kf = slice(all, {0,k,0}, {B,frames,Win}, {1,K,1});
        const int nk = kf.shape(1);
        if (nk <= 0) continue;
        auto sig = reshape(kf, {B,nk*step});
        const int start = k * Hop;
        const int end = std::min(total, start + nk * step);
        sig = slice(sig, {0,0}, {B,end-start}, {1,1});
        out = add(out, pad(sig, {1}, Shape{start}, Shape{total-end}));
        auto w = repeat(expand_dims(ones({Win}, float32), 0), nk, 0);
        w = reshape(w, {-1});
        w = slice(w, {0}, {end-start}, {1});
        weight = add(weight, pad(w, {0}, Shape{start}, Shape{total-end}));
    }
    auto recon = divide(out, expand_dims(maximum(weight, array(1e-7f, float32)), 0));
    return slice(recon, {0,Nfft/2}, {B,Nfft/2 + length}, {1,1});
}

array featureConversion(const array& x, bool inverse) { // [B,Fr,T,C]
    const int C = x.shape(3), half = C / 2;
    if (inverse) {
        auto re = astype(slice(x, {0,0,0,0}, {x.shape(0),x.shape(1),x.shape(2),half}, {1,1,1,1}), complex64);
        auto im = astype(slice(x, {0,0,0,half}, {x.shape(0),x.shape(1),x.shape(2),C}, {1,1,1,1}), complex64);
        auto comp = add(re, multiply(im, array(complex64_t(0.0f, 1.0f))));
        const int n = (comp.shape(2) - 1) * 2;
        return multiply(fft::irfft(comp, n, 2), array(std::sqrt(float(n)), float32));
    }
    const int n = x.shape(2);
    auto spec = fft::rfft(x, n, 2);
    auto scale = array(1.0f / std::sqrt(float(n)), float32);
    return concatenate({multiply(real(spec), scale), multiply(imag(spec), scale)}, -1);
}
}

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

// Same compact overview format as the Python worker: 480 bins, per-lane peak
// normalization, interleaved signed int8 (min,max), standard base64.
void emitWaveformEvent(const char* phase, const std::vector<float>& planar, int covered, int total, const char* laneId = nullptr) {
    constexpr int bins = 480;
    std::vector<int8_t> encoded(bins * 2, 0);
    float peak = 0.0f;
    float mins[bins], maxs[bins];
    for (int b = 0; b < bins; ++b) {
        const int start = int(int64_t(b) * total / bins);
        const int stop = std::min(total, int(int64_t(b + 1) * total / bins));
        float lo = 0.0f, hi = 0.0f;
        if (stop <= covered && stop > start) {
            lo = planar[start]; hi = lo;
            for (int c = 0; c < Channels; ++c)
                for (int k = start; k < stop; ++k) {
                    const float v = planar[static_cast<size_t>(c) * total + k];
                    lo = std::min(lo, v); hi = std::max(hi, v);
                }
        }
        mins[b] = lo; maxs[b] = hi;
        peak = std::max(peak, std::max(std::abs(lo), std::abs(hi)));
    }
    const float scale = peak > 1e-12f ? peak : 1.0f;
    for (int b = 0; b < bins; ++b) {
        encoded[2 * b] = static_cast<int8_t>(std::lrint(std::max(-1.0f, std::min(1.0f, mins[b] / scale)) * 127.0f));
        encoded[2 * b + 1] = static_cast<int8_t>(std::lrint(std::max(-1.0f, std::min(1.0f, maxs[b] / scale)) * 127.0f));
    }
    const char* id = laneId ? laneId : (std::strcmp(phase, "source") == 0 ? "mix" : "vocals");
    std::cout << "STEMLINE_EVENT {\"type\":\"waveform\",\"workerVersion\":\"0.4.0-native\",\"phase\":\"" << phase
              << "\",\"bins\":480,\"coveredFraction\":" << std::setprecision(5) << (float(covered) / float(std::max(1, total)))
              << ",\"coveredSamples\":" << covered << ",\"totalSamples\":" << total << ",\"lanes\":[{\"id\":\"" << id
              << "\",\"data\":\"" << base64(encoded) << "\"}]}\n" << std::flush;
}

void emitWaveformMulti(const char* phase, const std::vector<std::pair<const char*, const std::vector<float>*>>& lanes, int covered, int total) {
    constexpr int bins = 480;
    std::cout << "STEMLINE_EVENT {\"type\":\"waveform\",\"workerVersion\":\"0.4.0-native\",\"phase\":\"" << phase
              << "\",\"bins\":480,\"coveredFraction\":" << std::setprecision(5) << (float(covered)/float(std::max(1,total)))
              << ",\"coveredSamples\":" << covered << ",\"totalSamples\":" << total << ",\"lanes\":[";
    for (size_t li = 0; li < lanes.size(); ++li) {
        const std::vector<float>& planar = *lanes[li].second;
        // Live previews carry only the covered prefix of each channel plane,
        // while final stem events carry the full timeline. The channel stride
        // is therefore the actual plane length, not the total timeline length.
        if (planar.size() % 2 != 0) throw std::runtime_error("malformed stereo waveform event");
        const size_t plane = planar.size() / 2;
        std::vector<int8_t> encoded(bins*2, 0);
        std::vector<float> lo(bins,0), hi(bins,0); float peak = 0;
        for (int b = 0; b < bins; ++b) {
            const int start = int(int64_t(b)*total/bins), stop = std::min(total, int(int64_t(b+1)*total/bins));
            if (stop <= covered && stop > start) {
                lo[b] = hi[b] = planar[start];
                for (int c = 0; c < 2; ++c) for (int k = start; k < stop; ++k) {
                    const float v = planar[size_t(c)*plane+k]; lo[b]=std::min(lo[b],v); hi[b]=std::max(hi[b],v);
                }
            }
            peak = std::max(peak, std::max(std::abs(lo[b]),std::abs(hi[b])));
        }
        const float scale = peak > 1e-12f ? peak : 1.0f;
        for (int b = 0; b < bins; ++b) {
            encoded[2*b] = int8_t(std::lrint(std::max(-1.0f,std::min(1.0f,lo[b]/scale))*127));
            encoded[2*b+1] = int8_t(std::lrint(std::max(-1.0f,std::min(1.0f,hi[b]/scale))*127));
        }
        if (li) std::cout << ",";
        std::cout << "{\"id\":\"" << lanes[li].first << "\",\"data\":\"" << base64(encoded) << "\"}";
    }
    std::cout << "]}\n" << std::flush;
}

std::vector<float> readFloatFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open input: " + path);
    auto bytes = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<float> v(bytes / sizeof(float));
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size()*sizeof(float)));
    return v;
}

uint32_t le32(const unsigned char* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

void put16(std::ofstream& f, uint16_t v) { unsigned char b[2] = {uint8_t(v), uint8_t(v >> 8)}; f.write(reinterpret_cast<char*>(b), 2); }
void put32(std::ofstream& f, uint32_t v) { unsigned char b[4] = {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)}; f.write(reinterpret_cast<char*>(b), 4); }

// Reads interleaved IEEE float32 WAV (including WAVE_FORMAT_EXTENSIBLE), the
// snapshot format written by Stemline's JUCE job exporter.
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

// Band-limited windowed-sinc resampler (Blackman-Harris, 64 input taps).
// Used by the native job path to convert model-rate stems to project rate.
std::vector<float> resampleSinc(const std::vector<float>& in, int channels, int length, double srcRate, double dstRate, int outLength) {
    if (std::abs(srcRate - dstRate) < 1e-9) {
        std::vector<float> out(static_cast<size_t>(channels) * outLength, 0.0f);
        std::copy(in.begin(), in.begin() + std::min<size_t>(in.size(), out.size()), out.begin());
        return out;
    }
    constexpr int half = 64;
    // Match the conservative high-quality passband used by the reference
    // resampler; low-pass below destination Nyquist when downsampling.
    const double fc = 0.957 * std::min(1.0, dstRate / srcRate);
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

// Native equivalent of demix_mlx's fixed-chunk overlap/add for SCNet.
struct ScnetDemixResult { std::vector<float> stems; int chunks = 0; };
template <typename Callback>
ScnetDemixResult scnetDemix(const std::vector<float>& mix, int length, const std::unordered_map<std::string, array>& w, Callback&& preview) {
    constexpr int eff = 485100, step = eff / 4, fade = eff / 10, sources = 4, C = 2;
    int border = eff - step;
    std::vector<float> padded;
    if (length > 2 * border && border > 0) {
        const int total = length + 2 * border;
        padded.resize(size_t(C) * total);
        for (int c = 0; c < C; ++c) for (int k = 0; k < total; ++k) {
            int src;
            if (k < border) src = border - k;
            else if (k < border + length) src = k - border;
            else src = length - 2 - (k - border - length);
            padded[size_t(c)*total + k] = mix[size_t(c)*length + src];
        }
    } else {
        padded = mix;
        border = 0;
    }
    const int total = int(padded.size()) / C;
    std::vector<float> accumulated(size_t(sources*C)*total, 0.0f), counts(total, 0.0f);
    std::vector<float> fadeIn(fade), fadeOut(fade);
    for (int k = 0; k < fade; ++k) {
        const float t = float(k) / float(fade - 1);
        fadeIn[k] = t; fadeOut[k] = 1.0f - t;
    }
    ScnetDemixResult result;
    int i = 0;
    const int chunkTotal = (total + step - 1) / step;
    while (i < total) {
        const int chunkLen = std::min(eff, total - i);
        std::vector<float> part(size_t(C)*eff, 0.0f);
        for (int c = 0; c < C; ++c) std::copy(padded.begin()+size_t(c)*total+i, padded.begin()+size_t(c)*total+i+chunkLen, part.begin()+size_t(c)*eff);
        if (chunkLen < eff && chunkLen > eff / 2) {
            for (int c = 0; c < C; ++c) for (int j = 0; j < eff-chunkLen; ++j)
                part[size_t(c)*eff+chunkLen+j] = part[size_t(c)*eff+chunkLen-2-j];
        }
        auto x = reshape(array(part.data(), {2,eff}, float32, [](void*) {}), {1,2,eff});
        auto y = contiguous(astype(scnetForward(x, w), float32)); eval(y);
        const float* data = y.template data<float>();
        std::vector<float> window(eff, 1.0f);
        std::copy(fadeIn.begin(), fadeIn.end(), window.begin()); std::copy(fadeOut.begin(), fadeOut.end(), window.end()-fade);
        if (i == 0) std::fill(window.begin(), window.begin()+fade, 1.0f);
        if (i + eff >= total) std::fill(window.end()-fade, window.end(), 1.0f);
        for (int s = 0; s < sources; ++s) for (int c = 0; c < C; ++c) {
            const float* src = data + (s*C+c)*eff;
            float* dst = accumulated.data() + (s*C+c)*total + i;
            for (int j = 0; j < chunkLen; ++j) dst[j] += src[j] * window[j];
        }
        for (int j = 0; j < chunkLen; ++j) counts[i+j] += window[j];
        ++result.chunks;
        const int coveredEnd = std::min(i + chunkLen, total);
        const int covered = std::max(0, std::min(length, coveredEnd - border));
        if (covered > 0) {
            std::vector<std::vector<float>> partial(sources, std::vector<float>(size_t(C)*covered));
            for (int s = 0; s < sources; ++s) for (int c = 0; c < C; ++c)
                for (int k = 0; k < covered; ++k)
                    partial[s][size_t(c)*covered+k] = accumulated[(size_t(s)*C+c)*total+border+k] / std::max(counts[border+k], 1e-7f);
            preview(partial, covered, length, result.chunks, chunkTotal);
        }
        i += step;
    }
    result.stems.resize(size_t(sources*C)*length);
    for (int s = 0; s < sources; ++s) for (int c = 0; c < C; ++c) for (int k = 0; k < length; ++k)
        result.stems[(size_t(s)*C+c)*length+k] = accumulated[(size_t(s)*C+c)*total+border+k] / std::max(counts[border+k], 1e-7f);
    return result;
}


// Native MLX Metal HTDemucs inference with the same 11 s fixed-segment,
// four-fold overlap/add scheme as the fork's demix_mlx. Predictions are real
// partial estimates after each completed segment.
struct HtDemucsDemixResult { std::vector<float> stems; int chunks = 0; };
template <typename Callback>
HtDemucsDemixResult htDemucsDemix(const std::vector<float>& mix, int length, const stemline_mlx::HtDemucsWeights& weights, Callback&& preview) {
    constexpr int eff = 485100, overlap = 4, sources = 4, C = 2;
    constexpr int step = eff / overlap, fade = eff / 10;
    int border = eff - step;
    std::vector<float> padded;
    if (length > 2 * border && border > 0) {
        const int total = length + 2 * border;
        padded.resize(size_t(C) * total);
        for (int c = 0; c < C; ++c) for (int k = 0; k < total; ++k) {
            int src;
            if (k < border) src = border - k;
            else if (k < border + length) src = k - border;
            else src = length - 2 - (k - border - length);
            padded[size_t(c)*total + k] = mix[size_t(c)*length + src];
        }
    } else {
        padded = mix;
        border = 0;
    }
    const int total = int(padded.size()) / C;
    std::vector<float> accumulated(size_t(sources*C)*total, 0.0f), counts(total, 0.0f);
    std::vector<float> fadeIn(fade), fadeOut(fade);
    for (int k = 0; k < fade; ++k) {
        const float t = float(k) / float(fade - 1);
        fadeIn[k] = t; fadeOut[k] = 1.0f - t;
    }
    HtDemucsDemixResult result;
    int i = 0;
    const int chunkTotal = (total + step - 1) / step;
    while (i < total) {
        const int chunkLen = std::min(eff, total - i);
        std::vector<float> part(size_t(C)*eff, 0.0f);
        for (int c = 0; c < C; ++c) std::copy(padded.begin()+size_t(c)*total+i, padded.begin()+size_t(c)*total+i+chunkLen, part.begin()+size_t(c)*eff);
        if (chunkLen < eff && chunkLen > eff / 2) {
            for (int c = 0; c < C; ++c) for (int j = 0; j < eff-chunkLen; ++j)
                part[size_t(c)*eff+chunkLen+j] = part[size_t(c)*eff+chunkLen-2-j];
        }
        auto x = reshape(array(part.data(), {C,eff}, float32, [](void*) {}), {1,C,eff});
        auto y = stemline_mlx::htDemucsForward(x, weights, [&](float p, const std::string& stage) {
            const double progress = 0.12 + 0.76 * (double(result.chunks) + double(std::max(0.0f, std::min(1.0f, p)))) / double(std::max(1, chunkTotal));
            std::cout << "STEMLINE_EVENT {\"type\":\"progress\",\"workerVersion\":\"0.4.0-native\",\"stage\":\"separating\",\"progress\":" << progress
                      << ",\"message\":\"Separating on Metal  /  HTDemucs " << stage << "\"}\n" << std::flush;
        });
        eval(y);
        const float* data = y.template data<float>();
        std::vector<float> window(eff, 1.0f);
        std::copy(fadeIn.begin(), fadeIn.end(), window.begin()); std::copy(fadeOut.begin(), fadeOut.end(), window.end()-fade);
        if (i == 0) std::fill(window.begin(), window.begin()+fade, 1.0f);
        if (i + eff >= total) std::fill(window.end()-fade, window.end(), 1.0f);
        for (int s = 0; s < sources; ++s) for (int c = 0; c < C; ++c) {
            const float* src = data + (s*C+c)*eff;
            float* dst = accumulated.data() + (s*C+c)*total + i;
            for (int j = 0; j < chunkLen; ++j) dst[j] += src[j] * window[j];
        }
        for (int j = 0; j < chunkLen; ++j) counts[i+j] += window[j];
        ++result.chunks;
        const int coveredEnd = std::min(i + chunkLen, total);
        const int covered = std::max(0, std::min(length, coveredEnd - border));
        if (covered > 0) {
            std::vector<std::vector<float>> partial(sources, std::vector<float>(size_t(C)*covered));
            for (int s = 0; s < sources; ++s) for (int c = 0; c < C; ++c)
                for (int k = 0; k < covered; ++k)
                    partial[s][size_t(c)*covered+k] = accumulated[(size_t(s)*C+c)*total+border+k] / std::max(counts[border+k], 1e-7f);
            preview(partial, covered, length, result.chunks, chunkTotal);
        }
        i += step;
    }
    result.stems.resize(size_t(sources*C)*length);
    for (int s = 0; s < sources; ++s) for (int c = 0; c < C; ++c) for (int k = 0; k < length; ++k)
        result.stems[(size_t(s)*C+c)*length+k] = accumulated[(size_t(s)*C+c)*total+border+k] / std::max(counts[border+k], 1e-7f);
    return result;
}

int main(int argc, char** argv) {
    try {
        if (argc == 8 && std::string(argv[1]) == "--ht-job") {
            const auto jobStart = std::chrono::steady_clock::now();
            set_default_device(Device(Device::gpu));
            const std::filesystem::path jobDir = argv[4];
            const int targetRate = std::stoi(argv[5]), targetFrames = std::stoi(argv[6]);
            const std::string modelName = argv[7];
            int rate = 0, frames = 0;
            auto input = readWavFloat32(argv[3], rate, frames);
            if (frames <= 0) throw std::runtime_error("HTDemucs job input is empty");
            for (float v : input) if (!std::isfinite(v)) throw std::runtime_error("HTDemucs input is non-finite");
            const int sourceRate = rate, sourceFrames = frames;
            constexpr int modelRate = 44100;
            if (rate != modelRate) {
                const int converted = std::max(1, int(std::llround(double(frames) * modelRate / double(rate))));
                std::cout << "STEMLINE_EVENT {\"type\":\"progress\",\"workerVersion\":\"0.4.0-native\",\"stage\":\"loading_audio\",\"progress\":0.03,\"message\":\"Converting input to 44.1 kHz\"}\n" << std::flush;
                input = resampleSinc(input, Channels, frames, rate, modelRate, converted);
                frames = converted; rate = modelRate;
            }
            std::cout << "STEMLINE_EVENT {\"type\":\"environment\",\"workerVersion\":\"0.4.0-native\",\"platform\":\"macOS\",\"architecture\":\"arm64\",\"device\":\"mlx-metal\",\"mlxVersion\":\"0.33.0\"}\n" << std::flush;
            emitWaveformEvent("source", input, frames, frames);
            std::cout << "STEMLINE_EVENT {\"type\":\"progress\",\"workerVersion\":\"0.4.0-native\",\"stage\":\"loading_model\",\"progress\":0.06,\"message\":\"Loading native MLX HTDemucs weights\"}\n" << std::flush;
            auto weights = stemline_mlx::loadHtDemucsWeights(argv[2]);
            std::cout << "STEMLINE_EVENT {\"type\":\"progress\",\"workerVersion\":\"0.4.0-native\",\"stage\":\"separating\",\"progress\":0.12,\"message\":\"Separating on Metal  /  HTDemucs\"}\n" << std::flush;
            const char* ids[4] = {"drums","bass","other","vocals"};
            const char* labels[4] = {"Drums","Bass","Other","Vocals"};
            auto output = htDemucsDemix(input, frames, weights, [&](const std::vector<std::vector<float>>& partial, int covered, int total, int done, int chunks) {
                std::vector<std::pair<const char*, const std::vector<float>*>> lanes;
                for (int s = 0; s < 4; ++s) lanes.push_back({ids[s], &partial[s]});
                emitWaveformMulti("partial", lanes, covered, total);
                const double progress = 0.12 + 0.76 * double(done) / double(std::max(1, chunks));
                std::cout << "STEMLINE_EVENT {\"type\":\"progress\",\"workerVersion\":\"0.4.0-native\",\"stage\":\"separating\",\"progress\":" << progress
                          << ",\"message\":\"Separating on Metal  /  HTDemucs chunk " << done << " of " << chunks << "\"}\n" << std::flush;
            });
            std::cout << "STEMLINE_EVENT {\"type\":\"progress\",\"workerVersion\":\"0.4.0-native\",\"stage\":\"postprocessing\",\"progress\":0.88,\"message\":\"Converting stems to project rate\"}\n" << std::flush;
            std::vector<std::vector<float>> stems(4);
            float peaks[4];
            std::filesystem::create_directories(jobDir / "stems");
            for (int s = 0; s < 4; ++s) {
                std::vector<float> stem(size_t(frames)*2);
                for (int c = 0; c < 2; ++c) for (int k = 0; k < frames; ++k) stem[size_t(c)*frames+k] = output.stems[(size_t(s)*2+c)*frames+k];
                for (float v : stem) if (!std::isfinite(v)) throw std::runtime_error("native MLX HTDemucs produced non-finite output");
                auto converted = resampleSinc(stem, 2, frames, modelRate, targetRate, targetFrames);
                writeWavFloat32((jobDir/"stems"/(std::string(ids[s])+".wav")).string(), converted, 2, targetRate, targetFrames);
                float p = 0; for (float v : converted) p = std::max(p, std::abs(v)); peaks[s] = p;
                stems[s] = std::move(converted);
            }
            emitWaveformMulti("partial", {{"drums",&stems[0]},{"bass",&stems[1]},{"other",&stems[2]},{"vocals",&stems[3]}}, targetFrames, targetFrames);
            std::cout << "STEMLINE_EVENT {\"type\":\"progress\",\"workerVersion\":\"0.4.0-native\",\"stage\":\"postprocessing\",\"progress\":0.98,\"message\":\"Writing stems\"}\n" << std::flush;
            auto escaped = [](const std::string& v) { std::string r; for (char c : v) { if (c=='"'||c=='\\') r+='\\'; r+=c; } return r; };
            // High-resolution wall time from job start to manifest write, kept
            // in the manifest so fresh and restored results show real elapsed time.
            const double elapsedSeconds = std::chrono::duration<double> (std::chrono::steady_clock::now() - jobStart).count();
            std::ofstream manifest(jobDir/"manifest.json"); manifest.precision(7);
            manifest << "{\n  \"schema\": 1,\n  \"workerVersion\": \"0.4.0-native\",\n  \"jobId\": \"" << escaped(jobDir.filename().string())
                     << "\",\n  \"modelId\": \"htdemucs-4\",\n  \"modelName\": \"" << escaped(modelName)
                     << "\",\n  \"modelType\": \"htdemucs\",\n  \"device\": \"mlx-metal\",\n  \"mlxVersion\": \"0.33.0\",\n  \"bigshifts\": 1,\n  \"chunks\": " << output.chunks
                     << ",\n  \"sampleRate\": " << targetRate
                     << ",\n  \"frameCount\": " << targetFrames << ",\n  \"channels\": 2,\n  \"sourceSampleRate\": " << sourceRate
                     << ",\n  \"sourceFrameCount\": " << sourceFrames << ",\n  \"modelSampleRate\": " << modelRate
                     << ",\n  \"resampledOutput\": " << (targetRate != modelRate ? "true" : "false")
                     << ",\n  \"nativeHelper\": true,\n  \"elapsedSeconds\": " << std::fixed << std::setprecision(6) << elapsedSeconds
                     << std::defaultfloat << std::setprecision(7) << ",\n  \"stems\": [\n";
            for (int s = 0; s < 4; ++s) manifest << "    {\"id\":\"" << ids[s] << "\",\"label\":\"" << labels[s] << "\",\"file\":\"stems/" << ids[s] << ".wav\",\"peak\":" << peaks[s] << ",\"frames\":" << targetFrames << "}" << (s<3 ? "," : "") << "\n";
            manifest << "  ]\n}\n"; manifest.close();
            for (int s = 0; s < 4; ++s) std::cout << "STEMLINE_EVENT {\"type\":\"stem\",\"id\":\"" << ids[s] << "\",\"label\":\"" << labels[s] << "\",\"file\":\"stems/" << ids[s] << ".wav\",\"peak\":" << peaks[s] << ",\"frames\":" << targetFrames << "}\n";
            std::cout << "STEMLINE_EVENT {\"type\":\"complete\",\"workerVersion\":\"0.4.0-native\",\"device\":\"mlx-metal\",\"stems\":4}\n" << std::flush;
            return 0;
        }
        if (argc == 8 && std::string(argv[1]) == "--scnet-job") {
            const auto jobStart = std::chrono::steady_clock::now();
            set_default_device(Device(Device::gpu));
            const std::filesystem::path jobDir = argv[4];
            const int targetRate = std::stoi(argv[5]), targetFrames = std::stoi(argv[6]);
            const std::string modelName = argv[7];
            int rate = 0, frames = 0;
            auto input = readWavFloat32(argv[3], rate, frames);
            if (frames <= 0) throw std::runtime_error("SCNet job input is empty");
            for (float v : input) if (!std::isfinite(v)) throw std::runtime_error("SCNet job input is non-finite");
            const int sourceRate = rate, sourceFrames = frames;
            constexpr int modelRate = 44100;
            if (rate != modelRate) {
                const int converted = std::max(1, int(std::llround(double(frames) * modelRate / double(rate))));
                std::cout << "STEMLINE_EVENT {\"type\":\"progress\",\"workerVersion\":\"0.4.0-native\",\"stage\":\"loading_audio\",\"progress\":0.03,\"message\":\"Converting input to 44.1 kHz\"}\n" << std::flush;
                input = resampleSinc(input, Channels, frames, rate, modelRate, converted);
                frames = converted; rate = modelRate;
            }
            auto [weights, metadata] = load_safetensors(argv[2]);
            for (const char* key : {"encoder.0.SDlayer.convs.0.weight", "separation_net.dp_modules.0.lstm_freq.fwd.Wx", "decoder.0.0.conv.weight"})
                if (!weights.count(key)) throw std::runtime_error(std::string("missing SCNet weight ") + key);
            eval(weights.at("encoder.0.SDlayer.convs.0.weight"));
            std::cout << "STEMLINE_EVENT {\"type\":\"environment\",\"workerVersion\":\"0.4.0-native\",\"platform\":\"macOS\",\"architecture\":\"arm64\",\"device\":\"mlx-metal\",\"mlxVersion\":\"0.33.0\"}\n" << std::flush;
            emitWaveformEvent("source", input, frames, frames);
            std::cout << "STEMLINE_EVENT {\"type\":\"progress\",\"workerVersion\":\"0.4.0-native\",\"stage\":\"separating\",\"progress\":0.12,\"message\":\"Separating on Metal  /  SCNet\"}\n" << std::flush;
            // SCNet config requests input normalization before inference and
            // affine denormalization of every predicted stem afterwards.
            // Match the worker's float32 NumPy path: mono=(L+R)/2, then
            // mean/std reductions in float32. Double reductions differ
            // materially (std 0.14075 vs NumPy float32 0.12986 on the clip).
            std::vector<float> mono(frames);
            for (int k = 0; k < frames; ++k) mono[k] = (input[k] + input[frames+k]) * 0.5f;
            float mean = 0.0f;
            for (float v : mono) mean += v;
            mean /= float(frames);
            float variance = 0.0f;
            for (float v : mono) { const float d = v - mean; variance += d*d; }
            const float std = std::sqrt(variance / float(frames));
            if (!std::isfinite(std) || std < 1e-8f) throw std::runtime_error("SCNet input is silent or too quiet to normalize");
            std::vector<float> normalized(input.size());
            for (size_t i = 0; i < input.size(); ++i) normalized[i] = (input[i] - mean) / std;
            const char* ids[4] = {"drums","bass","other","vocals"};
            const char* labels[4] = {"Drums","Bass","Other","Vocals"};
            auto output = scnetDemix(normalized, frames, weights, [&](const std::vector<std::vector<float>>& partial, int covered, int total, int done, int chunks) {
                std::vector<std::pair<const char*, const std::vector<float>*>> lanes;
                for (int s = 0; s < 4; ++s) lanes.push_back({ids[s], &partial[s]});
                emitWaveformMulti("partial", lanes, covered, total);
                const double progress = 0.12 + 0.76 * double(done) / double(std::max(1, chunks));
                std::cout << "STEMLINE_EVENT {\"type\":\"progress\",\"workerVersion\":\"0.4.0-native\",\"stage\":\"separating\",\"progress\":" << progress
                          << ",\"message\":\"Separating on Metal  /  chunk " << done << " of " << chunks << "\"}\n" << std::flush;
            });
            std::cout << "STEMLINE_EVENT {\"type\":\"progress\",\"workerVersion\":\"0.4.0-native\",\"stage\":\"postprocessing\",\"progress\":0.88,\"message\":\"Converting stems to project rate\"}\n" << std::flush;
            std::filesystem::create_directories(jobDir / "stems");
            const float* data = output.stems.data();
            float peaks[4];
            for (int s = 0; s < 4; ++s) {
                std::vector<float> stem(static_cast<size_t>(frames)*2);
                for (int c = 0; c < 2; ++c)
                    std::copy(data + (s*2+c)*frames, data + (s*2+c+1)*frames, stem.begin() + c*frames);
                for (float& v : stem) v = v * std + mean;
                for (float v : stem) if (!std::isfinite(v)) throw std::runtime_error("SCNet produced non-finite audio");
                auto converted = resampleSinc(stem, Channels, frames, modelRate, targetRate, targetFrames);
                writeWavFloat32((jobDir / "stems" / (std::string(ids[s])+".wav")).string(), converted, Channels, targetRate, targetFrames);
                float p = 0; for (float v : converted) p = std::max(p, std::abs(v));
                peaks[s] = p;
            }
            auto escaped = [](const std::string& v) { std::string r; for (char c : v) { if (c=='"'||c=='\\') r+='\\'; r+=c; } return r; };
            // High-resolution wall time from job start to manifest write, kept
            // in the manifest so fresh and restored results show real elapsed time.
            const double elapsedSeconds = std::chrono::duration<double> (std::chrono::steady_clock::now() - jobStart).count();
            std::ofstream manifest(jobDir / "manifest.json");
            manifest.precision(7);
            manifest << "{\n  \"schema\": 1,\n  \"workerVersion\": \"0.4.0-native\",\n  \"jobId\": \"" << escaped(jobDir.filename().string())
                     << "\",\n  \"modelId\": \"scnet-small\",\n  \"modelName\": \"" << escaped(modelName)
                     << "\",\n  \"modelType\": \"scnet\",\n  \"device\": \"mlx-metal\",\n  \"bigshifts\": 1,\n  \"sampleRate\": " << targetRate
                     << ",\n  \"frameCount\": " << targetFrames << ",\n  \"channels\": 2,\n  \"sourceSampleRate\": " << sourceRate
                     << ",\n  \"sourceFrameCount\": " << sourceFrames << ",\n  \"modelSampleRate\": " << modelRate
                     << ",\n  \"resampledOutput\": " << (targetRate != modelRate ? "true" : "false")
                     << ",\n  \"nativeHelper\": true,\n  \"elapsedSeconds\": " << std::fixed << std::setprecision(6) << elapsedSeconds
                     << std::defaultfloat << std::setprecision(7) << ",\n  \"stems\": [\n";
            for (int s = 0; s < 4; ++s) {
                manifest << "    {\"id\":\"" << ids[s] << "\",\"label\":\"" << labels[s] << "\",\"file\":\"stems/" << ids[s] << ".wav\",\"peak\":" << peaks[s] << ",\"frames\":" << targetFrames << "}" << (s<3 ? "," : "") << "\n";
            }
            manifest << "  ]\n}\n"; manifest.close();
            for (int s = 0; s < 4; ++s)
                std::cout << "STEMLINE_EVENT {\"type\":\"stem\",\"id\":\"" << ids[s] << "\",\"label\":\"" << labels[s] << "\",\"file\":\"stems/" << ids[s] << ".wav\",\"peak\":" << peaks[s] << ",\"frames\":" << targetFrames << "}\n";
            std::cout << "STEMLINE_EVENT {\"type\":\"complete\",\"workerVersion\":\"0.4.0-native\",\"device\":\"mlx-metal\",\"stems\":4}\n" << std::flush;
            return 0;
        }
        if (argc == 6 && std::string(argv[1]) == "--scnet-forward") {
            set_default_device(Device(Device::gpu));
            auto [weights, metadata] = load_safetensors(argv[2]);
            std::ifstream in(argv[3], std::ios::binary);
            const int frames = std::stoi(argv[4]);
            std::vector<float> host(static_cast<size_t>(frames)*2);
            in.read(reinterpret_cast<char*>(host.data()), std::streamsize(host.size()*4));
            auto audio = reshape(array(host.data(), {2,frames}, float32, [](void*) {}), {1,2,frames});
            auto y = contiguous(astype(scnetForward(audio, weights), float32)); eval(y);
            std::ofstream out(argv[5], std::ios::binary);
            out.write(reinterpret_cast<const char*>(y.data<float>()), std::streamsize(y.size()*4));
            std::cout << "scnet native forward";
            for (auto d : y.shape()) std::cout << " " << d;
            std::cout << " finite=" << std::isfinite(y.data<float>()[0]) << "\n";
            return 0;
        }
        if (argc == 8 && std::string(argv[1]) == "--dualpath0") {
            set_default_device(Device(Device::gpu));
            auto [weights, metadata] = load_safetensors(argv[2]);
            std::ifstream in(argv[3], std::ios::binary);
            if (!in) throw std::runtime_error("cannot open dualpath input");
            const int B = std::stoi(argv[4]), Fr = std::stoi(argv[5]), T = std::stoi(argv[6]), C = 128;
            std::vector<float> host(static_cast<size_t>(B)*Fr*T*C);
            in.read(reinterpret_cast<char*>(host.data()), std::streamsize(host.size()*4));
            auto x = array(host.data(), {B,Fr,T,C}, float32, [](void*) {});
            auto y = contiguous(astype(scnetDualPath(x, weights, 0), float32)); eval(y);
            std::ofstream out(argv[7], std::ios::binary);
            out.write(reinterpret_cast<const char*>(y.data<float>()), std::streamsize(y.size()*4));
            std::cout << "scnet native dualpath0 finite=" << std::isfinite(y.data<float>()[0]) << "\n";
            return 0;
        }
        if (argc == 9 && std::string(argv[1]) == "--separation-net") {
            set_default_device(Device(Device::gpu));
            auto [weights, metadata] = load_safetensors(argv[2]);
            std::ifstream in(argv[3], std::ios::binary);
            if (!in) throw std::runtime_error("cannot open separation input");
            const int B = std::stoi(argv[4]), Fr = std::stoi(argv[5]), T = std::stoi(argv[6]), C = std::stoi(argv[7]);
            std::vector<float> host(static_cast<size_t>(B)*Fr*T*C);
            in.read(reinterpret_cast<char*>(host.data()), std::streamsize(host.size()*4));
            auto x = array(host.data(), {B,Fr,T,C}, float32, [](void*) {});
            auto y = contiguous(astype(scnetSeparationNet(x, weights), float32)); eval(y);
            std::ofstream out(argv[8], std::ios::binary);
            out.write(reinterpret_cast<const char*>(y.data<float>()), std::streamsize(y.size()*4));
            std::cout << "scnet native separation-net finite=" << std::isfinite(y.data<float>()[0]) << "\n";
            return 0;
        }
        if (argc == 7 && std::string(argv[1]) == "--conv-module0") {
            set_default_device(Device(Device::gpu));
            auto [weights, metadata] = load_safetensors(argv[2]);
            std::ifstream in(argv[3], std::ios::binary);
            if (!in) throw std::runtime_error("cannot open conv input");
            const int N = std::stoi(argv[4]), L = std::stoi(argv[5]);
            constexpr int C = 32;
            std::vector<float> host(static_cast<size_t>(N) * L * C);
            in.read(reinterpret_cast<char*>(host.data()), static_cast<std::streamsize>(host.size()*4));
            auto x = array(host.data(), {N,L,C}, float32, [](void*) {});
            auto y = astype(scnetConvModule(x, weights, "encoder.0.conv_modules.0.", 1, C), float32);
            y = contiguous(y); eval(y);
            std::ofstream out(argv[6], std::ios::binary);
            out.write(reinterpret_cast<const char*>(y.data<float>()), static_cast<std::streamsize>(y.size()*4));
            std::cout << "scnet native conv-module0 " << N << " " << L << " " << C << " finite=" << std::isfinite(y.data<float>()[0]) << "\n";
            return 0;
        }
        if (argc == 11 && std::string(argv[1]) == "--encoder-block") {
            set_default_device(Device(Device::gpu));
            auto [weights, metadata] = load_safetensors(argv[2]);
            const int block = std::stoi(argv[3]);
            std::ifstream in(argv[4], std::ios::binary);
            if (!in) throw std::runtime_error("cannot open SD block input");
            const int B = std::stoi(argv[5]), Fr = std::stoi(argv[6]), T = std::stoi(argv[7]), C = std::stoi(argv[8]);
            std::vector<float> host(static_cast<size_t>(B) * Fr * T * C);
            in.read(reinterpret_cast<char*>(host.data()), static_cast<std::streamsize>(host.size()*4));
            auto x = array(host.data(), {B,Fr,T,C}, float32, [](void*) {});
            auto result = scnetEncoderBlock(x, weights, block);
            auto skip = contiguous(astype(result.skip, float32));
            auto out = contiguous(astype(result.output, float32));
            eval(skip); eval(out);
            std::ofstream skipFile(argv[9], std::ios::binary);
            std::ofstream outFile(argv[10], std::ios::binary);
            skipFile.write(reinterpret_cast<const char*>(skip.data<float>()), skip.size()*4);
            outFile.write(reinterpret_cast<const char*>(out.data<float>()), out.size()*4);
            std::cout << "scnet native encoder-block " << block << " skip";
            for (auto d : skip.shape()) std::cout << " " << d;
            std::cout << " output";
            for (auto d : out.shape()) std::cout << " " << d;
            std::cout << " lengths";
            for (int n : result.lengths) std::cout << " " << n;
            std::cout << " originals";
            for (int n : result.originalLengths) std::cout << " " << n;
            std::cout << "\n";
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--inspect-weights") {
            auto [weights, metadata] = load_safetensors(argv[2]);
            if (weights.empty()) throw std::runtime_error("empty safetensors weight map");
            for (const char* key : {"encoder.0.SDlayer.convs.0.weight", "separation_net.dp_modules.0.lstm_time.fwd.Wx", "decoder.0.1.convtrs.0.weight"}) {
                if (!weights.count(key)) throw std::runtime_error(std::string("missing required tensor ") + key);
            }
            auto sample = astype(weights.at("encoder.0.SDlayer.convs.0.weight"), float32);
            eval(sample);
            std::cout << "scnet native weights " << weights.size() << " tensors; LSTM Wx shape";
            for (auto d : weights.at("separation_net.dp_modules.0.lstm_time.fwd.Wx").shape()) std::cout << " " << d;
            std::cout << "; sample " << sample.data<float>()[0] << "\n";
            return 0;
        }
        if (argc != 6) {
            std::cerr << "usage: stemline-mlx-scnet --stft|--roundtrip INPUT.f32 FRAMES CHANNELS OUTPUT.f32\n";
            return 2;
        }
        set_default_device(Device(Device::gpu));
        std::ifstream f(argv[2], std::ios::binary);
        if (!f) throw std::runtime_error("cannot open input");
        const int frames = std::stoi(argv[3]), channels = std::stoi(argv[4]);
        std::vector<float> host(static_cast<size_t>(frames) * channels);
        f.read(reinterpret_cast<char*>(host.data()), static_cast<std::streamsize>(host.size()*4));
        auto input = array(host.data(), {channels,frames}, float32, [](void*) {});
        auto result = astype(zeros({1}, float32), float32);
        if (std::string(argv[1]) == "--stft") {
            result = astype(stftScnet(input), float32);
        } else if (std::string(argv[1]) == "--roundtrip") {
            auto spec = stftScnet(input);
            result = transpose(astype(istftScnet(spec, frames), float32), {1,0});
        } else if (std::string(argv[1]) == "--features") {
            auto shaped = reshape(transpose(input, {1,0}), {1,1,frames,channels});
            auto forward = featureConversion(shaped, false);
            auto back = astype(featureConversion(forward, true), float32);
            result = reshape(back, {1,frames,channels});
        } else throw std::runtime_error("unknown mode");
        result = contiguous(result); eval(result);
        std::ofstream out(argv[argc-1], std::ios::binary);
        out.write(reinterpret_cast<const char*>(result.data<float>()), static_cast<std::streamsize>(result.size()*4));
        std::cout << "scnet native " << argv[1] << " shape";
        for (auto d : result.shape()) std::cout << " " << d;
        std::cout << "\n";
    } catch (const std::exception& e) { std::cerr << "scnet-native error: " << e.what() << "\n"; return 1; }
}
