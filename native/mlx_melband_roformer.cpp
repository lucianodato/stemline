// Native Apple MLX C++ implementation of Stemline's MelBand RoFormer
// inference for utility restoration models (de-reverb and de-noise).
//
// The graph follows MSST's models/bs_roformer/mel_band_roformer.py and the
// MLX reference in mlx-audio-separator using only mlx::core: no Python
// interpreter, PyTorch, NumPy, librosa or YAML at runtime.
#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mlx::core;

namespace {
constexpr int NFFT = 2048, Channels = 2;

// MelBand RoFormer hyper-parameters recovered from the converted checkpoint.
// The mel filter-bank layout is computed in native C++ with librosa's Slaney
// mel formula; it is checked against the band widths stored in the checkpoint.
struct MelArch {
    int dim = 0, depth = 0, heads = 0, dimHead = 0;
    int timeDepth = 0, freqDepth = 0, numStems = 0;
    int numBands = 0, maskLinears = 0;
    int hop = 441, chunkSamples = 352800, overlap = 2;
    std::vector<int> bandDims; // flattened (frequency x channel x complex) inputs per band
    std::vector<int> maskLayerIndices;
    std::vector<std::vector<int>> bandFreqs; // STFT frequency bins in each mel band
    std::vector<int> bandStartFreq;          // first STFT frequency bin of each band
    std::vector<int> freqIndices;            // flattened stereo (frequency*2+channel) gather order
    std::vector<float> bandsPerFrequency;    // overlap count for each STFT frequency bin
};

struct Weights {
    std::unordered_map<std::string, array> values;
    const array& at(const std::string& name) const {
        auto it = values.find(name);
        if (it == values.end()) throw std::runtime_error("Missing weight: " + name);
        return it->second;
    }
};

int parseIndex(const std::string& text, size_t& cursor) {
    const size_t start = cursor;
    int value = 0;
    while (cursor < text.size() && text[cursor] >= '0' && text[cursor] <= '9') {
        value = value * 10 + (text[cursor] - '0');
        ++cursor;
    }
    if (cursor == start) throw std::runtime_error("Malformed tensor index in " + text);
    return value;
}

// librosa.filters.mel(sr=44100, n_fft=2048, n_mels=numBands) with the default
// Slaney mel scale and Slaney area normalization. The model only consumes the
// binary support (weights > 0), and then forces DC into band 0 and Nyquist into
// the last band.
void computeMelLayout(MelArch& a) {
    constexpr double sampleRate = 44100.0;
    constexpr int nFreqs = NFFT / 2 + 1;
    const int nMels = a.numBands;
    if (nMels < 2) throw std::runtime_error("MelBand RoFormer requires at least two mel bands");
    auto hzToMel = [](double hz) {
        constexpr double fSp = 200.0 / 3.0;
        constexpr double minLogHz = 1000.0;
        constexpr double minLogMel = minLogHz / fSp;
        const double logstep = std::log(6.4) / 27.0;
        if (hz >= minLogHz) return minLogMel + std::log(hz / minLogHz) / logstep;
        return hz / fSp;
    };
    auto melToHz = [](double mel) {
        constexpr double fSp = 200.0 / 3.0;
        constexpr double minLogHz = 1000.0;
        constexpr double minLogMel = minLogHz / fSp;
        const double logstep = std::log(6.4) / 27.0;
        if (mel >= minLogMel) return minLogHz * std::exp(logstep * (mel - minLogMel));
        return fSp * mel;
    };
    std::vector<double> melFreqs(static_cast<size_t>(nMels + 2));
    const double minMel = hzToMel(0.0), maxMel = hzToMel(sampleRate / 2.0);
    for (int i = 0; i < nMels + 2; ++i)
        melFreqs[static_cast<size_t>(i)] = melToHz(minMel + (maxMel - minMel) * double(i) / double(nMels + 1));
    a.bandFreqs.assign(static_cast<size_t>(nMels), {});
    a.bandStartFreq.assign(static_cast<size_t>(nMels), 0);
    a.bandsPerFrequency.assign(static_cast<size_t>(nFreqs), 0.0f);
    for (int band = 0; band < nMels; ++band) {
        const double lo = melFreqs[static_cast<size_t>(band)];
        const double centre = melFreqs[static_cast<size_t>(band + 1)];
        const double hi = melFreqs[static_cast<size_t>(band + 2)];
        auto& freqs = a.bandFreqs[static_cast<size_t>(band)];
        for (int k = 0; k < nFreqs; ++k) {
            const double fftFreq = double(k) * sampleRate / double(NFFT);
            const double lower = (fftFreq - lo) / (centre - lo);
            const double upper = (hi - fftFreq) / (hi - centre);
            bool member = std::min(lower, upper) > 0.0;
            if (k == 0 && band == 0) member = true;
            if (k == nFreqs - 1 && band == nMels - 1) member = true;
            if (member) freqs.push_back(k);
        }
        if (freqs.empty()) throw std::runtime_error("Computed mel filter bank has an empty band");
        for (size_t i = 0; i < freqs.size(); ++i) {
            if (i == 0) a.bandStartFreq[static_cast<size_t>(band)] = freqs[i];
            if (freqs[i] != freqs.front() + int(i))
                throw std::runtime_error("Mel filter bank band is not a contiguous frequency range");
            a.bandsPerFrequency[static_cast<size_t>(freqs[i])] += 1.0f;
        }
        if (freqs.size() * Channels * 2 != static_cast<size_t>(a.bandDims[static_cast<size_t>(band)]))
            throw std::runtime_error("Checkpoint MelBand band widths do not match the librosa mel filter bank");
    }
    for (int f = 0; f < nFreqs; ++f)
        if (a.bandsPerFrequency[static_cast<size_t>(f)] < 1.0f)
            throw std::runtime_error("Mel filter bank does not cover every frequency");
    a.freqIndices.clear();
    for (int band = 0; band < nMels; ++band)
        for (int f : a.bandFreqs[static_cast<size_t>(band)])
            for (int c = 0; c < Channels; ++c)
                a.freqIndices.push_back(f * Channels + c);
}

MelArch inferMelArch(const Weights& w) {
    MelArch a;
    // MSST MelBand RoFormer has no global output normalization after the
    // transformer stack; only each time/frequency transformer ends in RMSNorm.
    a.dim = w.at("layers.0.0.layers.0.0.norm.gamma").shape(0);
    std::map<int, int> bands;
    std::map<int, std::set<int>> timeLayers, freqLayers;
    std::set<int> stems;
    std::set<int> maskLayerIndices;
    for (const auto& [name, value] : w.values) {
        if (name.rfind("band_split.to_features.", 0) == 0) {
            size_t cursor = 23;
            const int band = parseIndex(name, cursor);
            if (name.compare(cursor, std::string::npos, ".1.weight") == 0)
                bands[band] = value.shape(1);
        } else if (name.rfind("layers.", 0) == 0) {
            size_t cursor = 7;
            const int block = parseIndex(name, cursor);
            if (cursor >= name.size() || name[cursor] != '.') throw std::runtime_error("Malformed transformer tensor " + name);
            ++cursor;
            const int branch = parseIndex(name, cursor);
            if (cursor >= name.size() || name[cursor] != '.') throw std::runtime_error("Malformed transformer tensor " + name);
            ++cursor;
            if (branch != 0 && branch != 1) throw std::runtime_error("Unexpected transformer branch in " + name);
            if (name.compare(cursor, 7, "layers.") != 0) continue; // branch output norm: layers.N.B.norm.gamma
            cursor += 7;
            const int layer = parseIndex(name, cursor);
            a.depth = std::max(a.depth, block + 1);
            if (branch == 0) timeLayers[block].insert(layer);
            else freqLayers[block].insert(layer);
        } else if (name.rfind("mask_estimators.", 0) == 0) {
            size_t cursor = 16;
            const int stem = parseIndex(name, cursor);
            stems.insert(stem);
            const std::string marker = ".to_freqs.";
            if (name.compare(cursor, marker.size(), marker) == 0) {
                cursor += marker.size();
                parseIndex(name, cursor); // band
                if (cursor < name.size() && name[cursor] == '.') ++cursor;
                if (cursor < name.size() && name[cursor] == '0') ++cursor; // MLP sequential wrapper
                if (cursor < name.size() && name[cursor] == '.') ++cursor;
                const int linear = parseIndex(name, cursor);
                if (name.compare(cursor, std::string::npos, ".weight") == 0 ||
                    name.compare(cursor, std::string::npos, ".bias") == 0)
                    maskLayerIndices.insert(linear);
            }
        }
    }
    if (a.depth <= 0 || bands.empty() || stems.empty()) throw std::runtime_error("Checkpoint is not a MelBand RoFormer model");
    int expectedBand = 0;
    for (const auto& [index, width] : bands) {
        if (index != expectedBand) throw std::runtime_error("Checkpoint has non-contiguous MelBand bands");
        if (width <= 0 || width % (Channels * 2) != 0) throw std::runtime_error("Checkpoint has an invalid MelBand band width");
        a.bandDims.push_back(width);
        ++expectedBand;
    }
    a.numBands = expectedBand;
    int expectedStem = 0;
    for (const int stem : stems) {
        if (stem != expectedStem) throw std::runtime_error("Checkpoint has non-contiguous MelBand stem heads");
        ++expectedStem;
    }
    a.numStems = expectedStem;
    if (a.depth < 1 || timeLayers.size() != size_t(a.depth) || freqLayers.size() != size_t(a.depth))
        throw std::runtime_error("Checkpoint has incomplete MelBand transformer blocks");
    a.timeDepth = int(timeLayers[0].size());
    a.freqDepth = int(freqLayers[0].size());
    if (a.timeDepth < 1 || a.freqDepth < 1) throw std::runtime_error("Checkpoint has no transformer layers");
    for (int block = 0; block < a.depth; ++block) {
        if (int(timeLayers[block].size()) != a.timeDepth || int(freqLayers[block].size()) != a.freqDepth)
            throw std::runtime_error("Checkpoint has inconsistent MelBand transformer depths");
        if (timeLayers[block].count(0) == 0 || freqLayers[block].count(0) == 0)
            throw std::runtime_error("Checkpoint MelBand transformer layers are not zero-based");
        if (!w.values.count("layers." + std::to_string(block) + ".0.norm.gamma") ||
            !w.values.count("layers." + std::to_string(block) + ".1.norm.gamma"))
            throw std::runtime_error("Checkpoint is missing MelBand transformer output norms");
    }
    if (maskLayerIndices.size() < 2) throw std::runtime_error("Checkpoint has an invalid MelBand mask estimator");
    a.maskLayerIndices.assign(maskLayerIndices.begin(), maskLayerIndices.end());
    a.maskLinears = int(a.maskLayerIndices.size());
    for (int i = 0; i < a.maskLinears; ++i)
        if (a.maskLayerIndices[static_cast<size_t>(i)] != 2 * i)
            throw std::runtime_error("Checkpoint MelBand mask estimator layers are not contiguous");
    const auto& gates = w.at("layers.0.0.layers.0.0.to_gates.weight");
    const auto& qkv = w.at("layers.0.0.layers.0.0.to_qkv.weight");
    a.heads = gates.shape(0);
    if (a.heads <= 0 || qkv.shape(0) % (3 * a.heads) != 0) throw std::runtime_error("Checkpoint has an invalid MelBand attention shape");
    a.dimHead = qkv.shape(0) / (3 * a.heads);
    if (qkv.shape(1) != a.dim || gates.shape(1) != a.dim || a.heads * a.dimHead != qkv.shape(0) / 3)
        throw std::runtime_error("Checkpoint has inconsistent MelBand attention widths");
    computeMelLayout(a);
    return a;
}

array addb(const array& x, const array& b) { return add(x, b); }

array linear(const array& x, const array& weight, const array* bias = nullptr) {
    auto y = matmul(x, transpose(weight));
    return bias ? addb(y, *bias) : y;
}

array rms(const array& x, const array& gamma, float eps) {
    return fast::rms_norm(x, gamma, eps);
}

array gelu(const array& x) {
    return multiply(multiply(array(0.5f, float32), x),
                    add(array(1.0f, float32),
                        erf(multiply(x, array(0.7071067811865475f, float32)))));
}

array sl(const array& x, Shape start, Shape stop, Shape strides) {
    return slice(x, std::move(start), std::move(stop), std::move(strides));
}

array lastAxisRange(const array& x, int lo, int hi) {
    auto s = x.shape();
    Shape a(x.ndim(), 0), b(s.begin(), s.end()), st(x.ndim(), 1);
    a.back() = lo; b.back() = hi;
    return sl(x, a, b, st);
}

array attention(const array& x, const Weights& w, const std::string& p, const MelArch& a) {
    const int B = x.shape(0), N = x.shape(1);
    const int heads = a.heads, dimHead = a.dimHead;
    auto normed = rms(x, w.at(p + ".0.norm.gamma"), 1e-12f);
    auto qkv = linear(normed, w.at(p + ".0.to_qkv.weight"));
    qkv = reshape(qkv, {B, N, 3, heads, dimHead});
    auto q = transpose(reshape(sl(qkv, {0,0,0,0,0}, {B,N,1,heads,dimHead}, {1,1,1,1,1}), {B,N,heads,dimHead}), {0,2,1,3});
    auto k = transpose(reshape(sl(qkv, {0,0,1,0,0}, {B,N,2,heads,dimHead}, {1,1,1,1,1}), {B,N,heads,dimHead}), {0,2,1,3});
    auto v = transpose(reshape(sl(qkv, {0,0,2,0,0}, {B,N,3,heads,dimHead}, {1,1,1,1,1}), {B,N,heads,dimHead}), {0,2,1,3});
    q = fast::rope(q, dimHead, true, float(10000.0f), 1.0f, 0);
    k = fast::rope(k, dimHead, true, float(10000.0f), 1.0f, 0);
    auto out = fast::scaled_dot_product_attention(q, k, v, 1.0f / std::sqrt(float(dimHead)));
    auto gates = linear(normed, w.at(p + ".0.to_gates.weight"), &w.at(p + ".0.to_gates.bias"));
    gates = expand_dims(transpose(gates, {0,2,1}), 3);
    out = multiply(out, sigmoid(gates));
    out = reshape(transpose(out, {0,2,1,3}), {B,N,heads*dimHead});
    return linear(out, w.at(p + ".0.to_out.0.weight"));
}

array feedForward(const array& x, const Weights& w, const std::string& p) {
    auto h = rms(x, w.at(p + ".1.net.0.gamma"), 1e-12f);
    h = linear(h, w.at(p + ".1.net.1.weight"), &w.at(p + ".1.net.1.bias"));
    h = gelu(h);
    return linear(h, w.at(p + ".1.net.4.weight"), &w.at(p + ".1.net.4.bias"));
}

array transformer(const array& input, const Weights& w, int block, int branch, int layers, const MelArch& a) {
    auto x = input;
    for (int layer = 0; layer < layers; ++layer) {
        std::string p = "layers." + std::to_string(block) + "." + std::to_string(branch) + ".layers." + std::to_string(layer);
        x = add(x, attention(x, w, p, a));
        eval(x);
        x = add(x, feedForward(x, w, p));
        eval(x);
    }
    // MelBand RoFormer's Transformer applies a final RMSNorm after its layers.
    return rms(x, w.at("layers." + std::to_string(block) + "." + std::to_string(branch) + ".norm.gamma"), 1e-12f);
}

array hannWindow(int n) {
    auto k = arange(0, n, float32);
    auto angle = multiply(multiply(array(2.0f * 3.14159265358979323846f, float32), k), array(1.0f / float(n), float32));
    return multiply(array(0.5f, float32), subtract(array(1.0f, float32), cos(angle)));
}

array stft(const array& x, int hop) { // x: [rows, T] -> real/imag [rows, F, frames, 2]
    const int B = x.shape(0), T = x.shape(1), pad = NFFT / 2;
    auto left = flip(sl(x, {0,1}, {B,pad+1}, {1,1}), std::vector<int>{1});
    auto right = flip(sl(x, {0,T-pad-1}, {B,T-1}, {1,1}), std::vector<int>{1});
    auto padded = concatenate({left, x, right}, 1);
    const int frames = 1 + (padded.shape(1) - NFFT) / hop;
    auto window = hannWindow(NFFT);
    auto cols = reshape(arange(0, NFFT, 1), {1,NFFT});
    auto rows = multiply(reshape(arange(0, frames, 1), {frames,1}), array(hop, int32));
    auto indices = add(rows, cols);
    auto framed = take(padded, indices, 1);
    auto windowed = multiply(framed, window);
    auto spec = fft::rfft(windowed, NFFT, -1);
    auto out = stack({real(spec), imag(spec)}, -1);
    return transpose(out, {0,2,1,3});
}

array istft(const array& specIn, int hop, int length) { // [rows, F, frames, 2]
    const int B = specIn.shape(0), frames = specIn.shape(2);
    const int F = specIn.shape(1);
    auto re = reshape(astype(sl(specIn, {0,0,0,0}, {B,F,frames,1}, {1,1,1,1}), complex64), {B,F,frames});
    auto im = reshape(astype(sl(specIn, {0,0,0,1}, {B,F,frames,2}, {1,1,1,1}), complex64), {B,F,frames});
    auto imaginaryUnit = array(complex64_t(0.0f, 1.0f));
    auto spec = add(re, multiply(im, imaginaryUnit));
    spec = transpose(spec, {0,2,1});
    auto framesAll = lastAxisRange(fft::irfft(spec, NFFT, -1), 0, NFFT);
    auto window = hannWindow(NFFT);
    auto windowed = multiply(framesAll, window);
    const int total = (frames - 1) * hop + NFFT;
    array out = zeros({B,total}, float32);
    array windowSum = zeros({total}, float32);
    auto wsq = square(window);
    const int K = (NFFT + hop - 1) / hop;
    const int step = K * hop, gap = step - NFFT;
    for (int k = 0; k < K; ++k) {
        auto kf = sl(windowed, {0,k,0}, {B,frames,NFFT}, {1,K,1});
        const int numK = kf.shape(1);
        if (numK <= 0) continue;
        if (gap > 0) kf = pad(kf, {2}, Shape{0}, Shape{gap});
        auto ksig = reshape(kf, {B,numK*step});
        const int kstart = k * hop;
        int kend = kstart + numK * step;
        if (kend > total) {
            ksig = sl(ksig, {0,0}, {B,total-kstart}, {1,1});
            kend = total;
        }
        const int right = total - kend;
        if (right >= 0) out = add(out, pad(ksig, {1}, Shape{kstart}, Shape{right}));
        auto kw = wsq;
        if (gap > 0) kw = pad(kw, {0}, Shape{0}, Shape{gap});
        auto kwp = reshape(repeat(expand_dims(kw, 0), numK, 0), {-1});
        if (kstart + numK * step > total) kwp = sl(kwp, {0}, {total-kstart}, {1});
        const int wright = total - (kstart + kwp.shape(0));
        if (wright >= 0) windowSum = add(windowSum, pad(kwp, {0}, Shape{kstart}, Shape{wright}));
    }
    auto denom = maximum(windowSum, array(1e-7f, float32));
    auto recon = divide(out, expand_dims(denom, 0));
    return sl(recon, {0,NFFT/2}, {B,NFFT/2+length}, {1,1});
}

using MelPreview = std::function<void(const std::vector<std::vector<float>>&, int, int)>;

array runMelBand(const Weights& w, const MelArch& arch, const array& rawAudio) {
    // rawAudio [1,2,T] -> [numStems,2,T]
    const int T = rawAudio.shape(2);
    auto flat = reshape(rawAudio, {Channels,T});
    auto spec = stft(flat, arch.hop); // [2,1025,frames,2]
    const int F = spec.shape(1), frames = spec.shape(2);
    auto merged = reshape(transpose(reshape(spec, {1,Channels,F,frames,2}), {0,2,1,3,4}), {1,F*Channels,frames,2});
    const int fullSlots = F * Channels;
    const int gatheredSlots = int(arch.freqIndices.size());
    auto gatherIndices = array(arch.freqIndices.data(), {gatheredSlots}, int32);
    // Gather each mel band's overlapping STFT bins in frequency-major stereo
    // order, then fold complex real/imag into the per-band feature axis.
    auto gathered = take(merged, gatherIndices, 1); // [1,G,frames,2]
    auto x = reshape(transpose(gathered, {0,2,1,3}), {1,frames,gatheredSlots*2});

    // Band split: RMS-normalize and project each frequency band to dim.
    std::vector<array> projected;
    int cursor = 0;
    for (size_t band = 0; band < arch.bandDims.size(); ++band) {
        const int d = arch.bandDims[band];
        auto part = lastAxisRange(x, cursor, cursor + d);
        cursor += d;
        std::string p = "band_split.to_features." + std::to_string(band);
        auto h = rms(part, w.at(p + ".0.gamma"), 1e-12f);
        h = linear(h, w.at(p + ".1.weight"), &w.at(p + ".1.bias"));
        projected.push_back(h);
    }
    if (cursor != gatheredSlots * 2) throw std::runtime_error("MelBand bands do not cover the gathered STFT representation");
    x = stack(projected, 2); // [1,frames,bands,dim]
    eval(x);
    const int bands = x.shape(2);
    for (int block = 0; block < arch.depth; ++block) {
        auto xt = reshape(transpose(x, {0,2,1,3}), {bands,frames,arch.dim});
        xt = transformer(xt, w, block, 0, arch.timeDepth, arch);
        x = transpose(reshape(xt, {1,bands,frames,arch.dim}), {0,2,1,3});
        auto xf = reshape(x, {frames,bands,arch.dim});
        xf = transformer(xf, w, block, 1, arch.freqDepth, arch);
        x = reshape(xf, {1,frames,bands,arch.dim});
    }
    eval(x);

    // Mask estimators: three-linear-layer (Tanh) per-band MLPs with GLU output,
    // then scatter-add masks back onto the full STFT and average overlapping
    // mel-band estimates by the per-frequency band count.
    std::vector<array> stemMasks;
    for (int stem = 0; stem < arch.numStems; ++stem) {
        auto fullMask = zeros({1,fullSlots,frames,2}, float32);
        for (int band = 0; band < bands; ++band) {
            const int d = arch.bandDims[static_cast<size_t>(band)];
            auto feature = sl(x, {0,0,band,0}, {1,frames,band+1,arch.dim}, {1,1,1,1});
            feature = reshape(feature, {1,frames,arch.dim});
            std::string p = "mask_estimators." + std::to_string(stem) + ".to_freqs." + std::to_string(band) + ".0";
            auto h = feature;
            for (int linearIndex = 0; linearIndex < arch.maskLinears; ++linearIndex) {
                const int layer = arch.maskLayerIndices[static_cast<size_t>(linearIndex)];
                const std::string lp = p + "." + std::to_string(layer);
                h = linear(h, w.at(lp + ".weight"), &w.at(lp + ".bias"));
                if (linearIndex + 1 < arch.maskLinears)
                    h = tanh(h);
            }
            auto gateA = lastAxisRange(h, 0, d);
            auto gateB = lastAxisRange(h, d, 2*d);
            auto bandMask = multiply(gateA, sigmoid(gateB)); // [1,frames,4*numFreqs]
            // Fold the complex axis, then lay out [1, frequency-channel slots, frames, 2].
            bandMask = reshape(bandMask, {1,frames,d/2,2});
            bandMask = transpose(bandMask, {0,2,1,3});
            const int startFreq = arch.bandStartFreq[static_cast<size_t>(band)];
            const int endFreq = startFreq + int(arch.bandFreqs[static_cast<size_t>(band)].size());
            const int startSlot = startFreq * Channels;
            const int endSlot = endFreq * Channels;
            fullMask = slice_update_add(fullMask, astype(bandMask, float32),
                                        {0,startSlot,0,0}, {1,endSlot,frames,2}, {1,1,1,1});
        }
        eval(fullMask);
        stemMasks.push_back(fullMask);
    }
    auto masks = stack(stemMasks, 1); // [1,numStems,F*Channels,frames,2]
    eval(masks);
    std::vector<float> perSlot(static_cast<size_t>(fullSlots));
    for (int f = 0; f < F; ++f)
        for (int c = 0; c < Channels; ++c)
            perSlot[static_cast<size_t>(f * Channels + c)] = arch.bandsPerFrequency[static_cast<size_t>(f)];
    auto counts = array(perSlot.data(), {1,1,fullSlots,1,1}, float32);
    masks = divide(masks, maximum(counts, array(1e-8f, float32)));
    eval(masks);
    auto inputSpec = expand_dims(merged, 1); // [1,1,F*S,frames,2]
    auto r1 = lastAxisRange(inputSpec, 0, 1), i1 = lastAxisRange(inputSpec, 1, 2);
    auto r2 = lastAxisRange(masks, 0, 1), i2 = lastAxisRange(masks, 1, 2);
    auto rout = subtract(multiply(r1, r2), multiply(i1, i2));
    auto iout = add(multiply(r1, i2), multiply(i1, r2));
    auto modified = stack({rout, iout}, -1);
    modified = reshape(modified, {1,arch.numStems,F,Channels,frames,2});
    modified = transpose(modified, {0,1,3,2,4,5}); // [1,numStems,Channels,F,frames,2]
    if (frames > 0) {
        auto zeroDc = zeros({1,arch.numStems,Channels,1,frames,2}, modified.dtype());
        auto rest = sl(modified, {0,0,0,1,0,0}, {1,arch.numStems,Channels,F,frames,2}, {1,1,1,1,1,1});
        modified = concatenate({zeroDc, rest}, 3);
    }
    auto specFlat = reshape(modified, {arch.numStems*Channels,F,frames,2});
    auto recon = istft(specFlat, arch.hop, T);
    recon = reshape(recon, {arch.numStems,Channels,T});
    auto result = astype(recon, float32);
    eval(result);
    return result;
}

// Complete MelBand RoFormer separation over an arbitrary-length stereo clip.
// Mirrors the Python reference's reflected borders, overlap, linear crossfade
// windows and float32 accumulation. Returns [numStems, Channels, length].
std::vector<float> separateMelBand(const Weights& w, const MelArch& arch, const std::vector<float>& input, int length,
    const MelPreview& preview = {}) {
    const int stems = arch.numStems;
    const int chunk = arch.chunkSamples;
    const int overlap = arch.overlap > 0 ? arch.overlap : 2;
    const int step = chunk / overlap;
    const int fade = chunk / 10;
    int border = chunk - step;
    std::vector<float> padded;
    const float* source = input.data();
    int total = length;
    if (length > 2 * border) {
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
    std::vector<float> window(static_cast<size_t>(chunk), 1.0f);
    for (int i = 0; i < fade; ++i) {
        float a = static_cast<float>(i) / static_cast<float>(fade - 1);
        window[static_cast<size_t>(i)] = a;
        window[static_cast<size_t>(chunk - 1 - i)] = a;
    }
    int i = 0, chunkIndex = 0;
    while (i < total) {
        const int available = std::min(chunk, total - i);
        std::vector<float> part(static_cast<size_t>(Channels) * chunk, 0.0f);
        for (int c = 0; c < Channels; ++c) {
            const float* src = source + static_cast<size_t>(c) * total + i;
            auto* dst = part.data() + static_cast<size_t>(c) * chunk;
            std::copy(src, src + available, dst);
            if (available < chunk) {
                const int pad = chunk - available;
                if (available > chunk / 2) {
                    for (int k = 0; k < pad; ++k) dst[available + k] = dst[available - 2 - k];
                }
            }
        }
        auto chunkArray = array(part.data(), {1, Channels, chunk}, float32, [](void*) {});
        auto output = runMelBand(w, arch, chunkArray);
        eval(output);
        auto host = contiguous(astype(output, float32));
        eval(host);
        const float* out = host.data<float>();
        for (int s = 0; s < stems; ++s) {
            for (int c = 0; c < Channels; ++c) {
                auto* dst = result.data() + (static_cast<size_t>(s) * Channels + c) * total + i;
                const float* src = out + (static_cast<size_t>(s) * Channels + c) * chunk;
                auto* cnt = counter.data() + static_cast<size_t>(c) * total + i;
                for (int k = 0; k < available; ++k) {
                    float weight = window[static_cast<size_t>(k)];
                    if (i == 0 && k < fade) weight = 1.0f;
                    if (i + chunk >= total && k >= available - fade) weight = 1.0f;
                    dst[k] += src[k] * weight;
                    if (s == 0) cnt[k] += weight;
                }
            }
        }
        std::cerr << "[native] completed chunk " << chunkIndex++ << " at " << i << "\n";
        if (preview) {
            const int coveredEnd = std::min(i + available, total);
            const int covered = std::max(0, std::min(length, coveredEnd - border));
            if (covered > 0) {
                std::vector<std::vector<float>> partial(static_cast<size_t>(stems),
                                                        std::vector<float>(static_cast<size_t>(Channels) * covered));
                for (int s = 0; s < stems; ++s) {
                    for (int c = 0; c < Channels; ++c) {
                        for (int k = 0; k < covered; ++k) {
                            const size_t pos = static_cast<size_t>(c) * total + border + k;
                            const size_t value = (static_cast<size_t>(s) * Channels + c) * total + border + k;
                            partial[static_cast<size_t>(s)][static_cast<size_t>(c) * covered + k] = result[value] / std::max(counter[pos], 1e-7f);
                        }
                    }
                }
                preview(partial, covered, length);
            }
        }
        i += step;
    }
    std::vector<float> finals(static_cast<size_t>(stems) * Channels * length);
    for (int s = 0; s < stems; ++s) {
        for (int c = 0; c < Channels; ++c) {
            for (int k = 0; k < length; ++k) {
                const auto wgt = std::max(counter[static_cast<size_t>(c) * total + border + k], 1e-7f);
                finals[(static_cast<size_t>(s) * Channels + c) * length + k] = result[(static_cast<size_t>(s) * Channels + c) * total + border + k] / wgt;
            }
        }
    }
    return finals;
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
    constexpr int half = 32;
    // Match the conservative high-quality passband used by the reference
    // resampler; low-pass below destination Nyquist when downsampling.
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

// The pinned MelBand restoration catalog entries share one graph. Values that
// cannot be recovered from tensor shapes (hop, segment length, overlap and
// output stem contract) are pinned here per catalog model id.
struct MelVariant {
    std::string id;
    std::vector<std::string> maskStems;   // upstream model head names
    std::vector<std::string> outputStems; // published Stemline stem ids
    bool complement = true;
    int hop = 441, chunkSamples = 352800, overlap = 2;
};

MelVariant variantFor(const std::string& modelId, const MelArch& arch) {
    MelVariant v;
    if (arch.numStems != 1 || arch.dim != 384 || arch.depth != 6 || arch.timeDepth != 1 ||
        arch.freqDepth != 1 || arch.numBands != 60 || arch.maskLinears != 3)
        throw std::runtime_error("Checkpoint does not match the pinned MelBand RoFormer restoration architecture");
    if (modelId.empty() || modelId.find("dereverb") != std::string::npos || modelId.find("de-reverb") != std::string::npos) {
        v.id = "melband-dereverb";
        v.maskStems = {"noreverb"};
        v.outputStems = {"noreverb", "reverb"};
        v.complement = true;
        v.hop = 441; v.chunkSamples = 352800; v.overlap = 2;
    } else if (modelId.find("denoise") != std::string::npos || modelId.find("de-noise") != std::string::npos) {
        v.id = "melband-denoise";
        v.maskStems = {"dry"};
        v.outputStems = {"dry", "noise"};
        v.complement = true;
        v.hop = 441; v.chunkSamples = 352800; v.overlap = 4;
    } else {
        throw std::runtime_error("Unsupported MelBand RoFormer model id: " + modelId);
    }
    return v;
}

std::string labelForStem(const std::string& id) {
    if (id == "noreverb") return "Dry";
    if (id == "reverb") return "Reverb";
    if (id == "dry") return "Dry";
    if (id == "noise") return "Noise";
    return id;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "usage: stemline-mlx-melband --mb-forward WEIGHTS INPUT.f32 FRAMES OUTPUT.f32 [MODEL_ID]\n"
                         "       stemline-mlx-melband --mb-separate WEIGHTS INPUT.f32 FRAMES OUTPUT.f32 [MODEL_ID]\n"
                         "       stemline-mlx-melband --mb-job WEIGHTS INPUT.wav JOB_DIR TARGET_RATE TARGET_FRAMES MODEL_NAME [MODEL_ID]\n"
                         "       stemline-mlx-melband --mb-info WEIGHTS\n";
            return 2;
        }
        std::string mode = argv[1];
        if (mode == "--mb-info" && argc == 3) {
            auto [map, metadata] = load_safetensors(argv[2]);
            Weights w{std::move(map)};
            auto arch = inferMelArch(w);
            std::cout << "{\"dim\":" << arch.dim << ",\"depth\":" << arch.depth << ",\"heads\":" << arch.heads
                      << ",\"dimHead\":" << arch.dimHead << ",\"numStems\":" << arch.numStems
                      << ",\"numBands\":" << arch.numBands << ",\"timeDepth\":" << arch.timeDepth
                      << ",\"freqDepth\":" << arch.freqDepth << ",\"maskLinears\":" << arch.maskLinears
                      << ",\"gatherSlots\":" << arch.freqIndices.size() << ",\"bandFreqCounts\":[";
            for (size_t i = 0; i < arch.bandFreqs.size(); ++i) {
                if (i) std::cout << ",";
                std::cout << arch.bandFreqs[i].size();
            }
            std::cout << "],\"bandStartFreq\":[";
            for (size_t i = 0; i < arch.bandStartFreq.size(); ++i) {
                if (i) std::cout << ",";
                std::cout << arch.bandStartFreq[i];
            }
            std::cout << "],\"freqIndices\":[";
            for (size_t i = 0; i < arch.freqIndices.size(); ++i) {
                if (i) std::cout << ",";
                std::cout << arch.freqIndices[i];
            }
            std::cout << "]}\n";
            return 0;
        }
        if (mode == "--mb-forward" && (argc == 6 || argc == 7)) {
            set_default_device(Device(Device::gpu));
            setenv("MLX_METAL_PREWARM", "1", 0);
            auto [map, metadata] = load_safetensors(argv[2]);
            Weights w{std::move(map)};
            eval(std::vector<array>{w.at("layers.0.0.layers.0.0.norm.gamma")});
            auto arch = inferMelArch(w);
            auto variant = variantFor(argc == 7 ? argv[6] : "melband-dereverb", arch);
            arch.hop = variant.hop;
            const int frames = std::stoi(argv[4]);
            auto data = readFloatFile(argv[3]);
            if (static_cast<int>(data.size()) != Channels * frames) throw std::runtime_error("Input size does not match 2 x frames");
            auto raw = array(data.data(), {1,Channels,frames}, float32, [](void*) {});
            auto output = runMelBand(w, arch, raw);
            eval(output);
            auto host = astype(output, float32);
            host = contiguous(host);
            eval(host);
            std::ofstream out(argv[5], std::ios::binary);
            out.write(reinterpret_cast<const char*>(host.data<float>()), static_cast<std::streamsize>(host.size()*sizeof(float)));
            std::cout << "melband-roformer native output: [" << arch.numStems << "," << Channels << "," << frames << "] finite=" << std::isfinite(host.data<float>()[0]) << "\n";
            return 0;
        }
        if (mode == "--mb-separate" && (argc == 6 || argc == 7)) {
            set_default_device(Device(Device::gpu));
            auto [map, metadata] = load_safetensors(argv[2]);
            Weights w{std::move(map)};
            eval(std::vector<array>{w.at("layers.0.0.layers.0.0.norm.gamma")});
            auto arch = inferMelArch(w);
            auto variant = variantFor(argc == 7 ? argv[6] : "melband-dereverb", arch);
            arch.hop = variant.hop; arch.chunkSamples = variant.chunkSamples; arch.overlap = variant.overlap;
            const int frames = std::stoi(argv[4]);
            auto data = readFloatFile(argv[3]);
            if (static_cast<int>(data.size()) != Channels * frames) throw std::runtime_error("Input size does not match 2 x frames");
            auto output = separateMelBand(w, arch, data, frames);
            std::ofstream out(argv[5], std::ios::binary);
            out.write(reinterpret_cast<const char*>(output.data()), static_cast<std::streamsize>(output.size()*sizeof(float)));
            std::cout << "melband-roformer native separated: [" << arch.numStems << "," << Channels << "," << frames << "] chunks complete\n";
            return 0;
        }
        if (mode == "--mb-job" && (argc == 8 || argc == 9)) {
            const auto jobStart = std::chrono::steady_clock::now();
            set_default_device(Device(Device::gpu));
            const std::filesystem::path jobDir = argv[4];
            const int targetRate = std::stoi(argv[5]);
            const int targetFrames = std::stoi(argv[6]);
            const std::string modelName = argv[7];
            const std::string modelId = argc == 9 ? argv[8] : "melband-dereverb";
            int rate = 0, frames = 0;
            auto input = readWavFloat32(argv[3], rate, frames);
            if (frames <= 0) throw std::runtime_error("Native job input contains no audio frames");
            for (float sample : input) if (!std::isfinite(sample)) throw std::runtime_error("Native job input contains non-finite audio");
            const int sourceRate = rate, sourceFrames = frames;
            constexpr int modelRate = 44100;
            if (rate != modelRate) {
                const int modelFrames = std::max(1, int(std::llround(double(frames) * modelRate / double(rate))));
                std::cout << "STEMLINE_EVENT {\"type\":\"progress\",\"workerVersion\":\"0.4.0-native\",\"stage\":\"loading_audio\",\"progress\":0.03,\"message\":\"Converting input to 44.1 kHz\"}\n" << std::flush;
                input = resampleSinc(input, Channels, frames, rate, modelRate, modelFrames);
                frames = modelFrames;
                rate = modelRate;
            }
            auto [map, metadata] = load_safetensors(argv[2]);
            Weights w{std::move(map)};
            eval(std::vector<array>{w.at("layers.0.0.layers.0.0.norm.gamma")});
            auto arch = inferMelArch(w);
            auto variant = variantFor(modelId, arch);
            arch.hop = variant.hop; arch.chunkSamples = variant.chunkSamples; arch.overlap = variant.overlap;
            std::cout << "STEMLINE_EVENT {\"type\":\"environment\",\"workerVersion\":\"0.4.0-native\",\"platform\":\"macOS\",\"architecture\":\"arm64\",\"device\":\"mlx-metal\",\"mlxVersion\":\"0.33.0\"}\n" << std::flush;
            emitWaveformEvent("source", {{"mix", &input}}, frames, frames);
            const int step = arch.chunkSamples / std::max(1, arch.overlap);
            const int paddedTotal = frames > arch.chunkSamples ? frames + (arch.chunkSamples - step) : frames;
            const int totalChunks = (paddedTotal + step - 1) / step;
            std::cout << "STEMLINE_EVENT {\"type\":\"progress\",\"workerVersion\":\"0.4.0-native\",\"stage\":\"separating\",\"progress\":0.12,\"message\":\"Separating on Metal  /  1 pass\"}\n" << std::flush;
            int completedChunks = 0;
            auto targets = separateMelBand(w, arch, input, frames, [&](const std::vector<std::vector<float>>& partial, int covered, int total) {
                ++completedChunks;
                std::vector<std::pair<std::string, const std::vector<float>*>> lanes;
                for (size_t s = 0; s < partial.size(); ++s)
                    lanes.emplace_back(variant.maskStems[s], &partial[s]);
                emitWaveformEvent("partial", lanes, covered, total);
                const double progress = 0.12 + 0.80 * double(completedChunks) / double(std::max(1, totalChunks));
                std::cout << "STEMLINE_EVENT {\"type\":\"progress\",\"workerVersion\":\"0.4.0-native\",\"stage\":\"separating\",\"progress\":" << progress
                          << ",\"message\":\"Separating on Metal  /  chunk " << completedChunks << " of " << totalChunks << "\"}\n" << std::flush;
            });
            const size_t plane = static_cast<size_t>(Channels) * frames;
            std::map<std::string, std::vector<float>> modelStems;
            for (int s = 0; s < arch.numStems; ++s)
                modelStems[variant.maskStems[static_cast<size_t>(s)]] = std::vector<float>(targets.begin() + static_cast<size_t>(s) * plane,
                                                                                            targets.begin() + static_cast<size_t>(s + 1) * plane);
            if (variant.complement) {
                const auto& target = modelStems.at(variant.maskStems[0]);
                std::vector<float> residual(input.size());
                for (size_t i = 0; i < input.size(); ++i) residual[i] = input[i] - target[i];
                modelStems[variant.outputStems.back()] = std::move(residual);
            }
            std::cout << "STEMLINE_EVENT {\"type\":\"progress\",\"workerVersion\":\"0.4.0-native\",\"stage\":\"postprocessing\",\"progress\":0.92,\"message\":\"Converting stems to project rate\"}\n" << std::flush;
            std::map<std::string, std::vector<float>> finalStems;
            for (const auto& id : variant.outputStems) {
                auto found = modelStems.find(id);
                if (found == modelStems.end()) throw std::runtime_error("Missing predicted stem " + id);
                finalStems[id] = resampleSinc(found->second, Channels, frames, modelRate, targetRate, targetFrames);
            }
            std::filesystem::create_directories(jobDir / "stems");
            for (const auto& id : variant.outputStems)
                writeWavFloat32((jobDir / "stems" / (id + ".wav")).string(), finalStems.at(id), Channels, targetRate, targetFrames);
            auto peak = [](const std::vector<float>& v) { float p = 0; for (float q : v) p = std::max(p, std::abs(q)); return p; };
            auto escapedJson = [](const std::string& s) { std::string r; for (char c : s) { if (c == '"' || c == '\\') r += '\\'; r += c; } return r; };
            // High-resolution wall time from job start to manifest write, kept
            // in the manifest so fresh and restored results show real elapsed time.
            const double elapsedSeconds = std::chrono::duration<double> (std::chrono::steady_clock::now() - jobStart).count();
            std::ofstream manifest(jobDir / "manifest.json");
            manifest.precision(7);
            manifest << "{\n  \"schema\": 1,\n  \"workerVersion\": \"0.4.0-native\",\n  \"jobId\": \"" << escapedJson(jobDir.filename().string())
                     << "\",\n  \"modelId\": \"" << escapedJson(variant.id) << "\",\n  \"modelName\": \"" << escapedJson(modelName)
                     << "\",\n  \"modelType\": \"mel_band_roformer\",\n  \"device\": \"mlx-metal\",\n  \"bigshifts\": 1,\n  \"sampleRate\": " << targetRate
                     << ",\n  \"frameCount\": " << targetFrames << ",\n  \"channels\": 2,\n  \"sourceSampleRate\": " << sourceRate
                     << ",\n  \"sourceFrameCount\": " << sourceFrames << ",\n  \"modelSampleRate\": " << modelRate
                     << ",\n  \"resampledOutput\": " << (targetRate != modelRate ? "true" : "false")
                     << ",\n  \"nativeHelper\": true,\n  \"elapsedSeconds\": " << std::fixed << std::setprecision(6) << elapsedSeconds
                     << std::defaultfloat << std::setprecision(7) << ",\n  \"stems\": [\n";
            for (size_t i = 0; i < variant.outputStems.size(); ++i) {
                const auto& id = variant.outputStems[i];
                manifest << "    {\"id\":\"" << id << "\",\"label\":\"" << labelForStem(id) << "\",\"file\":\"stems/" << id
                         << ".wav\",\"peak\":" << peak(finalStems.at(id)) << ",\"frames\":" << targetFrames << "}"
                         << (i + 1 < variant.outputStems.size() ? "," : "") << "\n";
            }
            manifest << "  ]\n}\n";
            manifest.close();
            for (const auto& id : variant.outputStems)
                std::cout << "STEMLINE_EVENT {\"type\":\"stem\",\"id\":\"" << id << "\",\"label\":\"" << labelForStem(id)
                          << "\",\"file\":\"stems/" << id << ".wav\",\"peak\":" << peak(finalStems.at(id)) << ",\"frames\":" << targetFrames << "}\n";
            std::cout << "STEMLINE_EVENT {\"type\":\"complete\",\"workerVersion\":\"0.4.0-native\",\"device\":\"mlx-metal\",\"stems\":" << variant.outputStems.size() << "}\n" << std::flush;
            return 0;
        }
        std::cerr << "Unsupported native helper arguments\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "native-helper error: " << e.what() << "\n";
        return 1;
    }
}
