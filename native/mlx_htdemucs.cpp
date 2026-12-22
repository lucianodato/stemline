// Native MLX C++ HTDemucs 4 backend. Complete hybrid frequency/time inference
// on Metal: STFT, conv encoder/decoder stacks, cross-transformer, ISTFT and
// waveform/time-branch recombination. Also exposes layer-level parity CLIs.
#include <mlx/mlx.h>
#include "htdemucs_mlx.h"
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace mlx::core;
namespace {
constexpr int HTNfft = 4096, HTHop = 1024;

array hannWindow() {
    auto n = astype(arange(0, HTNfft, 1), float32);
    auto phase = multiply(multiply(n, array(2.0f * 3.14159265358979323846f / HTNfft, float32)), array(1.0f, float32));
    return multiply(astype(add(multiply(cos(phase), array(-1.0f, float32)), array(1.0f, float32)), float32), array(0.5f, float32));
}

// x [N,L] -> [N,F,frames,2], periodic Hann window, reflect pad, 1/sqrt(Nfft).
array spectroHann(const array& x) {
    const int N = x.shape(0), L = x.shape(1), pad = HTNfft / 2;
    auto left = flip(slice(x, {0,1}, {N,pad+1}, {1,1}), std::vector<int>{1});
    auto right = flip(slice(x, {0,L-pad-1}, {N,L-1}, {1,1}), std::vector<int>{1});
    auto padded = concatenate({left,x,right}, 1);
    const int frames = 1 + (padded.shape(1) - HTNfft) / HTHop;
    auto rows = multiply(reshape(arange(0, frames, 1), {frames,1}), array(HTHop, int32));
    auto indices = add(rows, reshape(arange(0, HTNfft, 1), {1,HTNfft}));
    auto framed = multiply(take(padded, indices, 1), hannWindow());
    auto spec = divide(fft::rfft(framed, HTNfft, -1), array(64.0f, float32));
    return transpose(stack({real(spec), imag(spec)}, -1), {0,2,1,3});
}

// spec [N,F,T,2] -> [N,length], normalized complex conversion and Hann synthesis.
array ispectroHann(const array& spec, int length) {
    const int N = spec.shape(0), F = spec.shape(1), T = spec.shape(2);
    auto re = astype(reshape(slice(spec,{0,0,0,0},{N,F,T,1},{1,1,1,1}), {N,F,T}), complex64);
    auto im = astype(reshape(slice(spec,{0,0,0,1},{N,F,T,2},{1,1,1,1}), {N,F,T}), complex64);
    auto c = add(re, multiply(im, array(complex64_t(0.0f,1.0f))));
    c = transpose(multiply(c, array(64.0f, complex64)), {0,2,1});
    auto frames = multiply(fft::irfft(c, HTNfft, -1), hannWindow());
    const int total = (T - 1) * HTHop + HTNfft;
    array out = zeros({N,total}, float32), count = zeros({total}, float32);
    auto wSq = multiply(hannWindow(), hannWindow());
    for (int k = 0; k < 4; ++k) {
        auto kf = slice(frames, {0,k,0}, {N,T,HTNfft}, {1,4,1});
        const int nk = kf.shape(1);
        if (nk <= 0) continue;
        const int start = k * HTHop, end = start + nk * HTNfft;
        out = add(out, pad(reshape(kf, {N,nk*HTNfft}), {1}, Shape{start}, Shape{total-end}));
        auto w = reshape(repeat(expand_dims(wSq,0), nk, 0), {-1});
        count = add(count, pad(w, {0}, Shape{start}, Shape{total-end}));
    }
    auto recon = divide(out, expand_dims(maximum(count, array(1e-7f, float32)), 0));
    return slice(recon, {0,HTNfft/2}, {N,HTNfft/2+length}, {1,1});
}

array sinEmbedding1d(int length, int dim, int shift = 0) {
    const int half = dim / 2;
    auto pos = astype(arange(shift, shift + length, 1), float32);
    auto adim = astype(arange(0, half, 1), float32);
    auto exponent = multiply(adim, array(-std::log(10000.0f) / float(half - 1), float32));
    auto phase = multiply(expand_dims(expand_dims(pos, 1), 2), expand_dims(expand_dims(exp(exponent), 0), 0));
    return concatenate({cos(phase), sin(phase)}, -1);
}

array sinEmbedding2d(int dModel, int height, int width) {
    const int half = dModel / 2;
    auto even = astype(arange(0, half, 2), float32);
    auto div = exp(multiply(even, array(-std::log(10000.0f) / float(half), float32)));
    auto posW = expand_dims(astype(arange(0, width, 1), float32), 1);
    auto posH = expand_dims(astype(arange(0, height, 1), float32), 1);
    auto peW = reshape(stack({sin(multiply(posW, div)), cos(multiply(posW, div))}, -1), {width, half});
    auto peH = reshape(stack({sin(multiply(posH, div)), cos(multiply(posH, div))}, -1), {height, half});
    auto pe = concatenate({repeat(expand_dims(peW, 0), height, 0), repeat(expand_dims(peH, 1), width, 1)}, -1);
    return expand_dims(pe, 0);
}

array groupNorm1(const array& x, const array* weight, const array* bias) {
    const int N=x.shape(0), L=x.shape(1), C=x.shape(2);
    auto h=fast::layer_norm(reshape(x,{N,1,L*C}),std::nullopt,std::nullopt,1e-5f);
    h=reshape(h,{N,L,C});
    return weight ? add(multiply(h,*weight),*bias) : h;
}
array gelu(const array& x) {
    return multiply(multiply(x,array(0.5f,float32)),add(array(1.0f,float32),erf(multiply(x,array(0.7071067811865475f,float32)))));
}
// Encoder DConv: two residual dilated-convolution layers.
array dconvEncoder(const array& x,const std::unordered_map<std::string,array>& w,const std::string& p,int channels,int hidden) {
    auto h=x;
    for(int d=0;d<2;++d){
        const std::string q=p+std::to_string(d)+".";
        auto z=conv1d(h,w.at(q+"conv1.weight"),1,int(d==0?1:2),int(d==0?1:2),1);
        z=add(z,w.at(q+"conv1.bias"));
        z=groupNorm1(z,&w.at(q+"norm1.weight"),&w.at(q+"norm1.bias"));
        z=gelu(z);
        z=add(conv1d(z,w.at(q+"conv2.weight"),1,0,1,1),w.at(q+"conv2.bias"));
        z=groupNorm1(z,&w.at(q+"norm2.weight"),&w.at(q+"norm2.bias"));
        auto a=slice(z,{0,0,0},{z.shape(0),z.shape(1),channels},{1,1,1});
        auto b=slice(z,{0,0,channels},{z.shape(0),z.shape(1),2*channels},{1,1,1});
        z=multiply(multiply(a,sigmoid(b)),w.at(q+"scale.scale"));
        h=add(h,z);
    }
    return h;
}
array dconvEncoder0(const array& x,const std::unordered_map<std::string,array>& w) {
    return dconvEncoder(x,w,"encoder.0.dconv.layers.",48,6);
}
// HTDemucs frequency encoder: Conv2d downsampling, GELU, DConv, 1x1 rewrite+GLU.
array encoderFreq(const array& x,const std::unordered_map<std::string,array>& w,int idx) {
    const std::string p="encoder."+std::to_string(idx)+".";
    const int outC=w.at(p+"conv.weight").shape(0), hidden=outC/8;
    auto y=add(conv2d(x,w.at(p+"conv.weight"),{4,1},{2,0},{1,1},1),w.at(p+"conv.bias"));
    y=gelu(y);
    const int B=y.shape(0),Fr=y.shape(1),T=y.shape(2),C=y.shape(3);
    auto z=reshape(dconvEncoder(reshape(y,{B*Fr,T,C}),w,p+"dconv.layers.",outC,hidden),{B,Fr,T,outC});
    auto out=add(conv2d(z,w.at(p+"rewrite.weight"),{1,1},{0,0},{1,1},1),w.at(p+"rewrite.bias"));
    auto a=slice(out,{0,0,0,0},{B,Fr,T,outC},{1,1,1,1});
    auto b=slice(out,{0,0,0,outC},{B,Fr,T,2*outC},{1,1,1,1});
    return multiply(a,sigmoid(b));
}
array encoderTime(const array& input,const std::unordered_map<std::string,array>& w,int idx) {
    const std::string p="tencoder."+std::to_string(idx)+".";
    const int outC=w.at(p+"conv.weight").shape(0), hidden=outC/8;
    auto x=input;
    const int L=x.shape(1);
    if(L%4) x=pad(x,{1},Shape{0},Shape{4-L%4});
    auto y=add(conv1d(x,w.at(p+"conv.weight"),4,2,1,1),w.at(p+"conv.bias"));
    y=gelu(y);
    y=dconvEncoder(y,w,p+"dconv.layers.",outC,hidden);
    auto z=add(conv1d(y,w.at(p+"rewrite.weight"),1,0,1,1),w.at(p+"rewrite.bias"));
    const int B=z.shape(0),T=z.shape(1);
    auto a=slice(z,{0,0,0},{B,T,outC},{1,1,1});
    auto b=slice(z,{0,0,outC},{B,T,2*outC},{1,1,1});
    return multiply(a,sigmoid(b));
}
// Frequency decoder layer (validated first for the deepest stage index0).
array decoderFreq(const array& input,const array& skip,const std::unordered_map<std::string,array>& w,int idx) {
    const std::string p="decoder."+std::to_string(idx)+".";
    const int inC=w.at(p+"conv_tr.weight").shape(3);
    auto x=add(input,skip);
    auto rw=add(conv2d(x,w.at(p+"rewrite.weight"),{1,1},{1,1},{1,1},1),w.at(p+"rewrite.bias"));
    const int B=rw.shape(0),Fr=rw.shape(1),T=rw.shape(2);
    auto a=slice(rw,{0,0,0,0},{B,Fr,T,inC},{1,1,1,1});
    auto b=slice(rw,{0,0,0,inC},{B,Fr,T,2*inC},{1,1,1,1});
    auto y=multiply(a,sigmoid(b));
    y=reshape(dconvEncoder(reshape(y,{B*Fr,T,inC}),w,p+"dconv.layers.",inC,inC/8),{B,Fr,T,inC});
    auto z=add(conv_transpose2d(y,w.at(p+"conv_tr.weight"),{4,1}),w.at(p+"conv_tr.bias"));
    z=slice(z,{0,2,0,0},{z.shape(0),z.shape(1)-2,z.shape(2),z.shape(3)},{1,1,1,1});
    return idx == 3 ? z : gelu(z);
}

array layerNorm(const array& x,const array& weight,const array& bias) {
    return fast::layer_norm(x,weight,bias,1e-5f);
}

// nn.Linear on the last axis: weight is [out,in], bias [out].
array linearLast(const array& x,const array& weight,const array& bias) {
    const int out=weight.shape(0),in=weight.shape(1);
    Shape lead(x.shape().begin(),x.shape().end()-1);
    Shape flat=lead; flat.push_back(in);
    Shape result=lead; result.push_back(out);
    auto y=matmul(reshape(x,flat),transpose(weight,{1,0}));
    return reshape(add(y,bias),result);
}

// Vendor MLX CrossTransformerEncoderMLX: even layers are self-attention on
// each branch, odd layers exchange keys/values across branches.
array transformerSelf(const array& x,const std::unordered_map<std::string,array>& w,const std::string& p) {
    const int B=x.shape(0),T=x.shape(1),C=x.shape(2),heads=8,D=C/heads;
    auto h=layerNorm(x,w.at(p+"norm1.weight"),w.at(p+"norm1.bias"));
    auto qkv=linearLast(h,w.at(p+"in_proj.weight"),w.at(p+"in_proj.bias"));
    auto q=slice(qkv,{0,0,0},{B,T,C},{1,1,1});
    auto k=slice(qkv,{0,0,C},{B,T,2*C},{1,1,1});
    auto v=slice(qkv,{0,0,2*C},{B,T,3*C},{1,1,1});
    q=transpose(reshape(q,{B,T,heads,D}),{0,2,1,3});
    k=transpose(reshape(k,{B,T,heads,D}),{0,2,1,3});
    v=transpose(reshape(v,{B,T,heads,D}),{0,2,1,3});
    auto attn=fast::scaled_dot_product_attention(q,k,v,1.0f/std::sqrt(float(D)));
    attn=reshape(transpose(attn,{0,2,1,3}),{B,T,C});
    attn=linearLast(attn,w.at(p+"out_proj.weight"),w.at(p+"out_proj.bias"));
    attn=multiply(attn,w.at(p+"gamma1.scale"));
    auto y=add(x,attn);
    auto h2=layerNorm(y,w.at(p+"norm2.weight"),w.at(p+"norm2.bias"));
    auto ff=linearLast(gelu(linearLast(h2,w.at(p+"linear1.weight"),w.at(p+"linear1.bias"))),w.at(p+"linear2.weight"),w.at(p+"linear2.bias"));
    ff=multiply(ff,w.at(p+"gamma2.scale"));
    y=add(y,ff);
    return groupNorm1(y,&w.at(p+"norm_out.weight"),&w.at(p+"norm_out.bias"));
}

array transformerCross(const array& q,const array& k,const std::unordered_map<std::string,array>& w,const std::string& p) {
    const int B=q.shape(0),Tq=q.shape(1),C=q.shape(2),heads=8,D=C/heads,Tk=k.shape(1);
    auto nq=layerNorm(q,w.at(p+"norm1.weight"),w.at(p+"norm1.bias"));
    auto nk=layerNorm(k,w.at(p+"norm2.weight"),w.at(p+"norm2.bias"));
    auto qh=transpose(reshape(linearLast(nq,w.at(p+"q_proj.weight"),w.at(p+"q_proj.bias")),{B,Tq,heads,D}),{0,2,1,3});
    auto kh=transpose(reshape(linearLast(nk,w.at(p+"k_proj.weight"),w.at(p+"k_proj.bias")),{B,Tk,heads,D}),{0,2,1,3});
    auto vh=transpose(reshape(linearLast(nk,w.at(p+"v_proj.weight"),w.at(p+"v_proj.bias")),{B,Tk,heads,D}),{0,2,1,3});
    auto attn=fast::scaled_dot_product_attention(qh,kh,vh,1.0f/std::sqrt(float(D)));
    attn=reshape(transpose(attn,{0,2,1,3}),{B,Tq,C});
    attn=linearLast(attn,w.at(p+"out_proj.weight"),w.at(p+"out_proj.bias"));
    attn=multiply(attn,w.at(p+"gamma1.scale"));
    auto y=add(q,attn);
    auto h2=layerNorm(y,w.at(p+"norm3.weight"),w.at(p+"norm3.bias"));
    auto ff=linearLast(gelu(linearLast(h2,w.at(p+"linear1.weight"),w.at(p+"linear1.bias"))),w.at(p+"linear2.weight"),w.at(p+"linear2.bias"));
    ff=multiply(ff,w.at(p+"gamma2.scale"));
    y=add(y,ff);
    return groupNorm1(y,&w.at(p+"norm_out.weight"),&w.at(p+"norm_out.bias"));
}

std::pair<array,array> crossTransformer(const array& x,const array& xt,const std::unordered_map<std::string,array>& w) {
    const int B=x.shape(0),Fr=x.shape(1),T1=x.shape(2),C=x.shape(3),T2=xt.shape(1);
    auto pos2=sinEmbedding2d(C,Fr,T1);
    pos2=reshape(transpose(pos2,{0,2,1,3}),{1,T1*Fr,C});
    auto xs=reshape(transpose(x,{0,2,1,3}),{B,T1*Fr,C});
    xs=add(layerNorm(xs,w.at("crosstransformer.norm_in.weight"),w.at("crosstransformer.norm_in.bias")),pos2);
    auto pe=transpose(sinEmbedding1d(T2,C),{1,0,2});
    auto ts=add(layerNorm(xt,w.at("crosstransformer.norm_in_t.weight"),w.at("crosstransformer.norm_in_t.bias")),pe);
    eval(xs); eval(ts);
    for (int idx=0;idx<5;++idx) {
        const std::string ps="crosstransformer.layers."+std::to_string(idx)+".";
        const std::string pt="crosstransformer.layers_t."+std::to_string(idx)+".";
        if (idx%2==0) {
            xs=transformerSelf(xs,w,ps); eval(xs);
            ts=transformerSelf(ts,w,pt); eval(ts);
        } else {
            auto old=xs;
            auto nx=transformerCross(xs,ts,w,ps); eval(nx);
            auto nt=transformerCross(ts,old,w,pt); eval(nt);
            xs=nx; ts=nt;
        }
        if (const char* trace=std::getenv("STEMLINE_HT_TRACE")) {
            if (std::string(trace)=="1") {
                auto sx=astype(xs,float32); eval(sx); auto st=astype(ts,float32); eval(st);
                std::cout<<"transformer "<<idx<<" xs finite="<<std::isfinite(sx.data<float>()[0])<<" first="<<sx.data<float>()[0]
                         <<" ts finite="<<std::isfinite(st.data<float>()[0])<<" first="<<st.data<float>()[0]<<"\n";
            }
        }
    }
    auto xout=transpose(reshape(xs,{B,T1,Fr,C}),{0,2,1,3});
    return {xout,ts};
}

// Time-branch decoder layer: rewrite GLU -> DConv -> transposed convolution.
array decoderTime(const array& input,const array& skip,const std::unordered_map<std::string,array>& w,int idx,int length) {
    const std::string p="tdecoder."+std::to_string(idx)+".";
    auto y=add(input,skip);
    y=add(conv1d(y,w.at(p+"rewrite.weight"),1,1,1,1),w.at(p+"rewrite.bias"));
    const int B=y.shape(0),T=y.shape(1),inC=w.at(p+"rewrite.weight").shape(2);
    auto a=slice(y,{0,0,0},{B,T,inC},{1,1,1});
    auto b=slice(y,{0,0,inC},{B,T,2*inC},{1,1,1});
    y=multiply(a,sigmoid(b));
    y=dconvEncoder(y,w,p+"dconv.layers.",inC,inC/8);
    if (const char* dump=std::getenv("STEMLINE_HT_DUMP_PRE")) {
        auto host=contiguous(astype(y,float32)); eval(host);
        std::ofstream dbg(dump,std::ios::binary);
        dbg.write(reinterpret_cast<const char*>(host.data<float>()),std::streamsize(host.size()*4));
    }
    auto z=add(conv_transpose1d(y,w.at(p+"conv_tr.weight"),4),w.at(p+"conv_tr.bias"));
    z=slice(z,{0,2,0},{z.shape(0),2+length,z.shape(2)},{1,1,1});
    return idx==3 ? z : gelu(z);
}

// Reflect padding along the last axis matching the reference mlx_pad1d.
array reflectPadLast(const array& x,int left,int right) {
    if (left==0 && right==0) return x;
    const int L=x.shape(x.ndim()-1), axis=x.ndim()-1;
    std::vector<array> parts;
    if (left>0) parts.push_back(take(x,flip(arange(1,left+1,1),{0}),axis));
    parts.push_back(x);
    if (right>0) parts.push_back(take(x,flip(arange(L-right-1,L-1,1),{0}),axis));
    return concatenate(parts,axis);
}

// Complete HTDemucs v4 hybrid forward for the pinned 48-channel checkpoint.
// mix [B,2,L] -> [B,4,2,L] in the vendor source order drums,bass,other,vocals.
array htDemucsForwardImpl(const array& mix,const std::unordered_map<std::string,array>& w,
                      const std::function<void(float,const std::string&)>& progress = {}) {
    auto report=[&](float p,const std::string& stage){ if(progress) progress(p,stage); };
    const int B=mix.shape(0),S=mix.shape(1),length=mix.shape(2);
    const int hl=HTHop,le=(length+hl-1)/hl,padFrames=hl/2*3;
    report(0.01f,"spectrogram");
    auto mixPadded=reflectPadLast(mix,padFrames,padFrames+le*hl-length);
    eval(mixPadded);
    const int paddedLen=mixPadded.shape(2);
    auto spec=spectroHann(reshape(mixPadded,{B*S,paddedLen})); eval(spec);
    const int frames=spec.shape(2);
    auto spec5=reshape(spec,{B,S,HTNfft/2+1,frames,2});
    auto z=slice(spec5,{0,0,0,2,0},{B,S,HTNfft/2,2+le,2},{1,1,1,1,1});
    auto x=reshape(transpose(z,{0,1,4,2,3}),{B,S*2,HTNfft/2,le});
    auto mu=mean(x,std::vector<int>{1,2,3},true);
    auto sigma=sqrt(var(x,std::vector<int>{1,2,3},true));
    x=divide(subtract(x,mu),add(sigma,array(1e-5f,float32)));
    x=transpose(x,{0,2,3,1}); eval(x);
    auto muT=mean(mix,std::vector<int>{1,2},true);
    auto sigmaT=sqrt(var(mix,std::vector<int>{1,2},true));
    auto xt=divide(subtract(mix,muT),add(sigmaT,array(1e-5f,float32)));
    xt=transpose(xt,{0,2,1}); eval(xt);
    if(const char* trace=std::getenv("STEMLINE_HT_TRACE")) if(std::string(trace)=="1") {
        auto s=contiguous(astype(x,float32)); eval(s); std::cout<<"norm x "; for(auto d:x.shape())std::cout<<d<<" "; std::cout<<" first="<<s.data<float>()[0]<<"\n";
        auto st=contiguous(astype(xt,float32)); eval(st); std::cout<<"norm xt "; for(auto d:xt.shape())std::cout<<d<<" "; std::cout<<" first="<<st.data<float>()[0]<<"\n";
    }
    std::vector<array> saved,savedT; std::vector<int> lengths,lengthsT;
    for(int idx=0;idx<4;++idx){
        lengths.push_back(x.shape(2));
        lengthsT.push_back(xt.shape(1));
        xt=encoderTime(xt,w,idx); eval(xt);
        savedT.push_back(xt);
        x=encoderFreq(x,w,idx);
        if(idx==0){
            auto emb=take(w.at("freq_emb.weight"),arange(0,x.shape(1),1),0);
            emb=reshape(astype(emb,float32),{1,x.shape(1),1,x.shape(3)});
            x=add(x,multiply(emb,array(2.0f,float32)));
        }
        eval(x); saved.push_back(x);
        if(const char* trace=std::getenv("STEMLINE_HT_TRACE")) if(std::string(trace)=="1") {
            auto sx=contiguous(astype(x,float32)); eval(sx); auto st=contiguous(astype(xt,float32)); eval(st);
            std::cout<<"encoder "<<idx<<" x"; for(auto d:x.shape())std::cout<<" "<<d; std::cout<<" first="<<sx.data<float>()[0]
                     <<" xt"; for(auto d:xt.shape())std::cout<<" "<<d; std::cout<<" first="<<st.data<float>()[0]<<"\n";
        }
    }
    report(0.18f,"encoder done");
    x=linearLast(x,w.at("channel_upsampler.weight"),w.at("channel_upsampler.bias")); eval(x);
    xt=linearLast(xt,w.at("channel_upsampler_t.weight"),w.at("channel_upsampler_t.bias")); eval(xt);
    if(const char* trace=std::getenv("STEMLINE_HT_TRACE")) if(std::string(trace)=="1") {
        auto sx=contiguous(astype(x,float32)); eval(sx); auto st=contiguous(astype(xt,float32)); eval(st);
        std::cout<<"upsample x"; for(auto d:x.shape())std::cout<<" "<<d; std::cout<<" first="<<sx.data<float>()[0]
                 <<" xt"; for(auto d:xt.shape())std::cout<<" "<<d; std::cout<<" first="<<st.data<float>()[0]<<"\n";
    }
    report(0.20f,"cross transformer");
    auto transformed=crossTransformer(x,xt,w);
    x=transformed.first; xt=transformed.second; eval(x); eval(xt);
    x=linearLast(x,w.at("channel_downsampler.weight"),w.at("channel_downsampler.bias")); eval(x);
    xt=linearLast(xt,w.at("channel_downsampler_t.weight"),w.at("channel_downsampler_t.bias")); eval(xt);
    if(const char* trace=std::getenv("STEMLINE_HT_TRACE")) if(std::string(trace)=="1") {
        auto sx=contiguous(astype(x,float32)); eval(sx); auto st=contiguous(astype(xt,float32)); eval(st);
        std::cout<<"downsample x"; for(auto d:x.shape())std::cout<<" "<<d; std::cout<<" first="<<sx.data<float>()[0]
                 <<" xt"; for(auto d:xt.shape())std::cout<<" "<<d; std::cout<<" first="<<st.data<float>()[0]<<"\n";
    }
    report(0.72f,"decoder");
    for(int idx=0;idx<4;++idx){
        auto skip=saved.back(); saved.pop_back(); lengths.pop_back();
        auto dec=decoderFreq(x,skip,w,idx); eval(dec); x=dec;
        auto skipT=savedT.back(); savedT.pop_back();
        const int lengthT=lengthsT.back(); lengthsT.pop_back();
        auto tdec=decoderTime(xt,skipT,w,idx,lengthT); eval(tdec); xt=tdec;
        if(const char* trace=std::getenv("STEMLINE_HT_TRACE")) if(std::string(trace)=="1") {
            auto sx=contiguous(astype(x,float32)); eval(sx); auto st=contiguous(astype(xt,float32)); eval(st);
            std::cout<<"decoder "<<idx<<" x"; for(auto d:x.shape())std::cout<<" "<<d; std::cout<<" first="<<sx.data<float>()[0]
                     <<" xt"; for(auto d:xt.shape())std::cout<<" "<<d; std::cout<<" first="<<st.data<float>()[0]<<"\n";
        }
    }
    report(0.86f,"synthesis");
    auto xs=transpose(x,{0,3,1,2});
    xs=add(multiply(xs,add(sigma,array(1e-5f,float32))),mu);
    const int Fr=x.shape(1),T=x.shape(2);
    xs=reshape(xs,{B,4,S,2,Fr,T});
    xs=transpose(xs,{0,1,2,4,5,3}); eval(xs);
    // Add the Nyquist bin back as zero (frequency high pad one) and the two
    // analysis/synthesis frame margins, then run inverse STFT.
    xs=pad(xs,std::vector<std::pair<int,int>>{{0,0},{0,0},{0,0},{0,1},{2,2},{0,0}});
    const int leIspec=le*hl+2*padFrames, nSpec=B*4*2;
    xs=reshape(xs,{nSpec,HTNfft/2+1,T+4,2});
    auto wav=ispectroHann(xs,leIspec);
    wav=slice(wav,{0,padFrames},{nSpec,padFrames+length},{1,1});
    auto xwav=reshape(wav,{B,4,2,length});
    auto xts=transpose(xt,{0,2,1});
    xts=add(multiply(xts,add(sigmaT,array(1e-5f,float32))),muT);
    xts=reshape(xts,{B,4,2,length});
    auto out=add(xwav,xts);
    out=contiguous(astype(out,float32)); eval(out);
    report(1.0f,"done");
    return out;
}
}

namespace stemline_mlx {
HtDemucsWeights loadHtDemucsWeights(const std::string& safetensorsPath) {
    auto [weights,metadata]=load_safetensors(safetensorsPath);
    for(const char* key:{"freq_emb.weight","encoder.0.conv.weight","encoder.3.conv.weight",
                         "tencoder.0.conv.weight","tencoder.3.conv.weight","decoder.0.conv_tr.weight",
                         "decoder.3.conv_tr.weight","tdecoder.0.conv_tr.weight","tdecoder.3.conv_tr.weight",
                         "channel_upsampler.weight","channel_upsampler_t.weight","channel_downsampler.weight","channel_downsampler_t.weight",
                         "crosstransformer.norm_in.weight","crosstransformer.norm_in_t.weight",
                         "crosstransformer.layers.0.in_proj.weight","crosstransformer.layers.1.q_proj.weight",
                         "crosstransformer.layers.4.linear2.weight","crosstransformer.layers_t.0.in_proj.weight",
                         "crosstransformer.layers_t.1.q_proj.weight","crosstransformer.layers_t.4.linear2.weight"})
        if(!weights.count(key)) throw std::runtime_error(std::string("missing HTDemucs tensor ")+key);
    return weights;
}

mlx::core::array htDemucsForward(const mlx::core::array& mix,const HtDemucsWeights& weights,
                                  const std::function<void(float,const std::string&)>& progress) {
    return htDemucsForwardImpl(mix,weights,progress);
}
}

#ifndef STEMLINE_HTDEMUCS_LIBRARY
int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "--inspect-weights") {
            set_default_device(Device(Device::gpu));
            auto [w, metadata] = load_safetensors(argv[2]);
            for (const char* key : {"encoder.0.conv.weight", "decoder.0.conv_tr.weight",
                                    "tencoder.0.conv.weight", "tdecoder.0.conv_tr.weight",
                                    "crosstransformer.layers.0.linear1.weight",
                                    "crosstransformer.layers_t.0.linear1.weight",
                                    "channel_downsampler.weight", "channel_upsampler.weight"})
                if (!w.count(key)) throw std::runtime_error(std::string("missing HTDemucs tensor ") + key);
            auto sample = astype(w.at("encoder.0.conv.weight"), float32); eval(sample);
            std::cout << "htdemucs native weights " << w.size() << " tensors; encoder.0.conv";
            for (auto d : w.at("encoder.0.conv.weight").shape()) std::cout << " " << d;
            std::cout << "; sample " << sample.data<float>()[0] << "\n";
            return 0;
        }
        if (argc == 6 && (std::string(argv[1]) == "--spectro" || std::string(argv[1]) == "--roundtrip")) {
            set_default_device(Device(Device::gpu));
            const int N = std::stoi(argv[3]), length = std::stoi(argv[4]);
            std::ifstream in(argv[2], std::ios::binary);
            std::vector<float> host(size_t(N)*length);
            in.read(reinterpret_cast<char*>(host.data()), std::streamsize(host.size()*4));
            auto x = array(host.data(), {N,length}, float32, [](void*) {});
            auto spec = spectroHann(x);
            auto y = std::string(argv[1]) == "--spectro" ? astype(spec, float32) : ispectroHann(spec, length);
            y = contiguous(astype(y, float32)); eval(y);
            std::ofstream out(argv[5], std::ios::binary);
            out.write(reinterpret_cast<const char*>(y.data<float>()), std::streamsize(y.size()*4));
            std::cout << "htdemucs native " << argv[1] << " shape";
            for (auto d : y.shape()) std::cout << " " << d;
            std::cout << "\n";
            return 0;
        }
        if (argc == 6 && std::string(argv[1]) == "--embeddings") {
            set_default_device(Device(Device::gpu));
            const int length = std::stoi(argv[2]), dim = std::stoi(argv[3]), height = std::stoi(argv[4]);
            auto e1 = contiguous(astype(sinEmbedding1d(length, dim), float32));
            auto e2 = contiguous(astype(sinEmbedding2d(dim, height, 17), float32));
            eval(e1); eval(e2);
            std::ofstream out(argv[5], std::ios::binary);
            out.write(reinterpret_cast<const char*>(e1.data<float>()), std::streamsize(e1.size()*4));
            out.write(reinterpret_cast<const char*>(e2.data<float>()), std::streamsize(e2.size()*4));
            std::cout << "htdemucs native embeddings 1d " << length << " " << dim << " 2d " << height << " 17 " << dim << "\n";
            return 0;
        }
        if (argc == 7 && std::string(argv[1]) == "--dconv-encoder0") {
            set_default_device(Device(Device::gpu));
            auto [w,metadata]=load_safetensors(argv[2]);
            const int N=std::stoi(argv[4]),L=std::stoi(argv[5]);
            std::ifstream in(argv[3],std::ios::binary);
            std::vector<float> host(size_t(N)*L*48);
            in.read(reinterpret_cast<char*>(host.data()),std::streamsize(host.size()*4));
            auto x=array(host.data(),{N,L,48},float32,[](void*){});
            auto y=contiguous(astype(dconvEncoder0(x,w),float32)); eval(y);
            std::ofstream out(argv[6],std::ios::binary); out.write(reinterpret_cast<const char*>(y.data<float>()),std::streamsize(y.size()*4));
            std::cout<<"htdemucs native dconv-encoder0 "<<N<<" "<<L<<" finite="<<std::isfinite(y.data<float>()[0])<<"\n";
            return 0;
        }
        if (argc == 7 && std::string(argv[1]) == "--dconv-encoder2") {
            set_default_device(Device(Device::gpu));
            auto [w,metadata]=load_safetensors(argv[2]);
            const int N=std::stoi(argv[4]),L=std::stoi(argv[5]);
            std::ifstream in(argv[3],std::ios::binary);
            std::vector<float> host(size_t(N)*L*192);
            in.read(reinterpret_cast<char*>(host.data()),std::streamsize(host.size()*4));
            auto y=contiguous(astype(dconvEncoder(array(host.data(),{N,L,192},float32,[](void*){}),w,"encoder.2.dconv.layers.",192,24),float32)); eval(y);
            std::ofstream out(argv[6],std::ios::binary); out.write(reinterpret_cast<const char*>(y.data<float>()),std::streamsize(y.size()*4));
            std::cout<<"htdemucs native dconv-encoder2 "<<N<<" "<<L<<" finite="<<std::isfinite(y.data<float>()[0])<<"\n";
            return 0;
        }
        if (argc == 8 && std::string(argv[1]) == "--encoder0-freq") {
            set_default_device(Device(Device::gpu));
            auto [w,metadata]=load_safetensors(argv[2]);
            const int B=std::stoi(argv[4]),Fr=std::stoi(argv[5]),T=std::stoi(argv[6]);
            std::ifstream in(argv[3],std::ios::binary);
            std::vector<float> host(size_t(B)*Fr*T*4);
            in.read(reinterpret_cast<char*>(host.data()),std::streamsize(host.size()*4));
            auto x=array(host.data(),{B,Fr,T,4},float32,[](void*){});
            auto y=contiguous(astype(encoderFreq(x,w,0),float32)); eval(y);
            std::ofstream out(argv[7],std::ios::binary); out.write(reinterpret_cast<const char*>(y.data<float>()),std::streamsize(y.size()*4));
            std::cout<<"htdemucs native encoder0-freq shape";
            for(auto d:y.shape()) std::cout<<" "<<d;
            std::cout<<" finite="<<std::isfinite(y.data<float>()[0])<<"\n";
            return 0;
        }
        if (argc == 10 && std::string(argv[1]) == "--encoder-freq") {
            set_default_device(Device(Device::gpu));
            auto [w,metadata]=load_safetensors(argv[3]);
            const int idx=std::stoi(argv[2]),B=std::stoi(argv[5]),Fr=std::stoi(argv[6]),T=std::stoi(argv[7]),C=std::stoi(argv[8]);
            std::ifstream in(argv[4],std::ios::binary);
            std::vector<float> host(size_t(B)*Fr*T*C);
            in.read(reinterpret_cast<char*>(host.data()),std::streamsize(host.size()*4));
            auto y=contiguous(astype(encoderFreq(array(host.data(),{B,Fr,T,C},float32,[](void*){}),w,idx),float32)); eval(y);
            std::ofstream out(argv[9],std::ios::binary); out.write(reinterpret_cast<const char*>(y.data<float>()),std::streamsize(y.size()*4));
            std::cout<<"htdemucs native encoder-freq "<<idx<<" shape";
            for(auto d:y.shape()) std::cout<<" "<<d;
            std::cout<<" finite="<<std::isfinite(y.data<float>()[0])<<"\n";
            return 0;
        }
        if (argc == 9 && std::string(argv[1]) == "--encoder-time") {
            set_default_device(Device(Device::gpu));
            auto [w,metadata]=load_safetensors(argv[3]);
            const int idx=std::stoi(argv[2]),B=std::stoi(argv[5]),T=std::stoi(argv[6]),C=std::stoi(argv[7]);
            std::ifstream in(argv[4],std::ios::binary);
            std::vector<float> host(size_t(B)*T*C);
            in.read(reinterpret_cast<char*>(host.data()),std::streamsize(host.size()*4));
            auto y=contiguous(astype(encoderTime(array(host.data(),{B,T,C},float32,[](void*){}),w,idx),float32)); eval(y);
            std::ofstream out(argv[8],std::ios::binary); out.write(reinterpret_cast<const char*>(y.data<float>()),std::streamsize(y.size()*4));
            std::cout<<"htdemucs native encoder-time "<<idx<<" shape";
            for(auto d:y.shape()) std::cout<<" "<<d;
            std::cout<<" finite="<<std::isfinite(y.data<float>()[0])<<"\n";
            return 0;
        }
        if (argc == 11 && std::string(argv[1]) == "--decoder-freq") {
            set_default_device(Device(Device::gpu));
            auto [w,metadata]=load_safetensors(argv[3]);
            const int idx=std::stoi(argv[2]),B=std::stoi(argv[5]),Fr=std::stoi(argv[6]),T=std::stoi(argv[7]),C=std::stoi(argv[8]);
            std::ifstream in(argv[4],std::ios::binary), skipIn(argv[9],std::ios::binary);
            std::vector<float> host(size_t(B)*Fr*T*C), skipHost(host.size());
            in.read(reinterpret_cast<char*>(host.data()),std::streamsize(host.size()*4));
            skipIn.read(reinterpret_cast<char*>(skipHost.data()),std::streamsize(skipHost.size()*4));
            auto y=contiguous(astype(decoderFreq(array(host.data(),{B,Fr,T,C},float32,[](void*){}),array(skipHost.data(),{B,Fr,T,C},float32,[](void*){}),w,idx),float32)); eval(y);
            std::ofstream out(argv[10],std::ios::binary); out.write(reinterpret_cast<const char*>(y.data<float>()),std::streamsize(y.size()*4));
            std::cout<<"htdemucs native decoder-freq "<<idx<<" shape";
            for(auto d:y.shape()) std::cout<<" "<<d;
            std::cout<<" finite="<<std::isfinite(y.data<float>()[0])<<"\n";
            return 0;
        }
        if (argc == 11 && std::string(argv[1]) == "--decoder-time") {
            set_default_device(Device(Device::gpu));
            auto [w,metadata]=load_safetensors(argv[3]);
            const int idx=std::stoi(argv[2]),B=std::stoi(argv[5]),T=std::stoi(argv[6]),C=std::stoi(argv[7]),length=std::stoi(argv[8]);
            std::ifstream in(argv[4],std::ios::binary), skipIn(argv[9],std::ios::binary);
            std::vector<float> host(size_t(B)*T*C), skipHost(host.size());
            in.read(reinterpret_cast<char*>(host.data()),std::streamsize(host.size()*4));
            skipIn.read(reinterpret_cast<char*>(skipHost.data()),std::streamsize(skipHost.size()*4));
            auto y=contiguous(astype(decoderTime(array(host.data(),{B,T,C},float32,[](void*){}),array(skipHost.data(),{B,T,C},float32,[](void*){}),w,idx,length),float32)); eval(y);
            std::ofstream out(argv[10],std::ios::binary); out.write(reinterpret_cast<const char*>(y.data<float>()),std::streamsize(y.size()*4));
            std::cout<<"htdemucs native decoder-time "<<idx<<" shape";
            for(auto d:y.shape()) std::cout<<" "<<d;
            std::cout<<" finite="<<std::isfinite(y.data<float>()[0])<<"\n";
            return 0;
        }
        if (argc == 10 && std::string(argv[1]) == "--cross-transformer") {
            set_default_device(Device(Device::gpu));
            auto [w,metadata]=load_safetensors(argv[2]);
            const int B=std::stoi(argv[4]),Fr=std::stoi(argv[5]),T11=std::stoi(argv[6]),C=std::stoi(argv[7]);
            std::ifstream in(argv[3],std::ios::binary), tin(argv[8],std::ios::binary);
            std::vector<float> host(size_t(B)*Fr*T11*C);
            in.read(reinterpret_cast<char*>(host.data()),std::streamsize(host.size()*4));
            tin.seekg(0,std::ios::end); const size_t tBytes=size_t(tin.tellg()); tin.seekg(0);
            const int T2=int(tBytes/(size_t(B)*C*4));
            std::vector<float> thost(tBytes/4);
            tin.read(reinterpret_cast<char*>(thost.data()),std::streamsize(tBytes));
            auto result=crossTransformer(array(host.data(),{B,Fr,T11,C},float32,[](void*){}),array(thost.data(),{B,T2,C},float32,[](void*){}),w);
            // Output path is a prefix: write <prefix>.x.f32 and <prefix>.t.f32.
            const std::string prefix=argv[9];
            auto ox=contiguous(astype(result.first,float32)); auto ot=contiguous(astype(result.second,float32)); eval(ox); eval(ot);
            std::ofstream outx(prefix+".x.f32",std::ios::binary); outx.write(reinterpret_cast<const char*>(ox.data<float>()),std::streamsize(ox.size()*4));
            std::ofstream outt(prefix+".t.f32",std::ios::binary); outt.write(reinterpret_cast<const char*>(ot.data<float>()),std::streamsize(ot.size()*4));
            std::cout<<"htdemucs native cross-transformer x"; for(auto d:ox.shape())std::cout<<" "<<d;
            std::cout<<" t"; for(auto d:ot.shape())std::cout<<" "<<d; std::cout<<" finite="<<std::isfinite(ox.data<float>()[0])<<"\n";
            return 0;
        }
        if (argc == 7 && std::string(argv[1]) == "--forward") {
            set_default_device(Device(Device::gpu));
            auto [w,metadata]=load_safetensors(argv[2]);
            const int B=std::stoi(argv[4]),S=std::stoi(argv[5]);
            std::ifstream in(argv[3],std::ios::binary);
            in.seekg(0,std::ios::end); const size_t bytes=size_t(in.tellg()); in.seekg(0);
            const int length=int(bytes/(size_t(B)*S*4));
            std::vector<float> host(bytes/4); in.read(reinterpret_cast<char*>(host.data()),std::streamsize(bytes));
            auto out=htDemucsForwardImpl(array(host.data(),{B,S,length},float32,[](void*){}),w);
            std::ofstream outp(argv[6],std::ios::binary); outp.write(reinterpret_cast<const char*>(out.data<float>()),std::streamsize(out.size()*4));
            std::cout<<"htdemucs native forward shape"; for(auto d:out.shape())std::cout<<" "<<d; std::cout<<" finite="<<std::isfinite(out.data<float>()[0])<<"\n";
            return 0;
        }
        std::cerr << "usage: stemline-mlx-htdemucs --inspect-weights FILE | --spectro|--roundtrip INPUT.f32 N LENGTH OUTPUT.f32\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "htdemucs-native error: " << e.what() << "\n"; return 1;
    }
}
#endif
