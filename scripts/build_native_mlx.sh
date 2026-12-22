#!/usr/bin/env bash
# Compile Stemline's native MLX C++ inference helper against MLX headers and
# dylibs supplied by the staged/installed package. The helper has no Python,
# Torch or libav dependency.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MLX_ROOT="${STEMLINE_MLX_ROOT:-$ROOT/build/StemlineRuntime/app/site-packages/mlx}"
OUT="${STEMLINE_NATIVE_OUT:-$ROOT/build/native/bin/stemline-mlx-native}"
if [[ ! -f "$MLX_ROOT/include/mlx/mlx.h" || ! -f "$MLX_ROOT/lib/libmlx.dylib" ]]; then
    echo "MLX headers/libraries not found under $MLX_ROOT. Run scripts/package_backend.sh first." >&2
    exit 1
fi
mkdir -p "$(dirname "$OUT")" "$ROOT/build/native/lib"
cp "$MLX_ROOT/lib/libmlx.dylib" "$MLX_ROOT/lib/libjaccl.dylib" "$MLX_ROOT/lib/mlx.metallib" "$ROOT/build/native/lib/"
/usr/bin/clang++ -std=c++20 -O3 -Wall -Wextra -isystem "$MLX_ROOT/include" \
    "$ROOT/native/mlx_bs_roformer.cpp" -L"$MLX_ROOT/lib" -lmlx \
    -Wl,-rpath,@loader_path/../lib -o "$OUT"
/usr/bin/clang++ -std=c++20 -O3 -Wall -Wextra -isystem "$MLX_ROOT/include" \
    "$ROOT/native/mlx_mdx23c.cpp" -L"$MLX_ROOT/lib" -lmlx \
    -Wl,-rpath,@loader_path/../lib -o "$(dirname "$OUT")/stemline-mlx-mdx23c"
/usr/bin/clang++ -std=c++20 -O3 -Wall -Wextra -isystem "$MLX_ROOT/include" \
    "$ROOT/native/mlx_melband_roformer.cpp" -L"$MLX_ROOT/lib" -lmlx \
    -Wl,-rpath,@loader_path/../lib -o "$(dirname "$OUT")/stemline-mlx-melband"
/usr/bin/clang++ -std=c++20 -O3 -Wall -Wextra -isystem "$MLX_ROOT/include" \
    -DSTEMLINE_HTDEMUCS_LIBRARY \
    "$ROOT/native/mlx_scnet.cpp" "$ROOT/native/mlx_htdemucs.cpp" -L"$MLX_ROOT/lib" -lmlx \
    -Wl,-rpath,@loader_path/../lib -o "$(dirname "$OUT")/stemline-mlx-scnet"
/usr/bin/clang++ -std=c++20 -O3 -Wall -Wextra -isystem "$MLX_ROOT/include" \
    "$ROOT/native/mlx_htdemucs.cpp" -L"$MLX_ROOT/lib" -lmlx \
    -Wl,-rpath,@loader_path/../lib -o "$(dirname "$OUT")/stemline-mlx-htdemucs"
# Pure C++ checkpoint preparation tool. It has no Python, PyTorch or MLX
# runtime dependency; the app invokes it after verifying a downloaded model.
/usr/bin/clang++ -std=c++20 -O3 -Wall -Wextra \
    "$ROOT/native/model_convert.cpp" -o "$(dirname "$OUT")/stemline-model-convert"
echo "Built native MLX helper: $OUT"
du -h "$OUT"
