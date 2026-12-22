// Native MLX Metal HTDemucs 4 inference API shared by the standalone
// stemline-mlx-htdemucs helper and the unified job runner.
#pragma once

#include <mlx/mlx.h>

#include <functional>
#include <string>
#include <unordered_map>
#include <utility>

namespace stemline_mlx {

using HtDemucsWeights = std::unordered_map<std::string, mlx::core::array>;

// Load and validate the converted float16 MLX checkpoint.
HtDemucsWeights loadHtDemucsWeights (const std::string& safetensorsPath);

// Run the complete hybrid (spectrogram + waveform) graph on Metal.
// mix is float32 [batch, 2, length]; the result is float32
// [batch, 4, 2, length] in drums, bass, other, vocals order.
mlx::core::array htDemucsForward (const mlx::core::array& mix,
                                  const HtDemucsWeights& weights,
                                  const std::function<void (float, const std::string&)>& progress = {});

} // namespace stemline_mlx
