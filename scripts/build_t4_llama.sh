#!/usr/bin/env bash
set -euo pipefail

# Turing sm_75 (NVIDIA Tesla T4) optimized llama.cpp builder for Kaggle 2xT4.
# Produces a portable, stripped archive (~35-50 MB) that loads in ~25s on Kaggle
# with zero PTX JIT stall and zero CPU SIGILL on Kaggle Intel Xeon hosts.

LLAMA_REF="${LLAMA_REF:-master}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
BUILD_DIR="${BUILD_DIR:-/tmp/llama-t4-build}"
DIST_DIR="${DIST_DIR:-$(pwd)/dist}"
JOBS="${JOBS:-$(nproc)}"

export PATH="${CUDA_HOME}/bin:${PATH}"
export CUDACXX="${CUDA_HOME}/bin/nvcc"

echo "==> Building llama.cpp (${LLAMA_REF}) for NVIDIA Tesla T4 (sm_75)"
nvcc --version

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}" "${DIST_DIR}"

git clone --depth 1 --branch "${LLAMA_REF}" https://github.com/ggml-org/llama.cpp.git "${BUILD_DIR}/src" \
  || {
    git clone https://github.com/ggml-org/llama.cpp.git "${BUILD_DIR}/src"
    git -C "${BUILD_DIR}/src" checkout "${LLAMA_REF}"
  }

COMMIT_SHA="$(git -C "${BUILD_DIR}/src" rev-parse --short HEAD)"
COMMIT_FULL="$(git -C "${BUILD_DIR}/src" rev-parse HEAD)"
COMMIT_DATE="$(git -C "${BUILD_DIR}/src" log -1 --format=%ci)"
BUILD_DATE_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "==> Source commit: ${COMMIT_SHA} (${COMMIT_DATE})"

# Sanity check: ensure Qwen4 pre-tokenizer / architecture support exists (b12986+)
if ! grep -rqi "qwen4" "${BUILD_DIR}/src/src" "${BUILD_DIR}/src/include" 2>/dev/null; then
  echo "ERROR: This llama.cpp ref (${COMMIT_SHA}) does not appear to include Qwen4 support." >&2
  exit 1
fi
if ! grep -qi 'tokenizer_pre == "qwen4"' "${BUILD_DIR}/src/src/llama-vocab.cpp" 2>/dev/null; then
  echo "ERROR: This llama.cpp ref (${COMMIT_SHA}) is missing qwen4 pre-tokenizer support in src/llama-vocab.cpp." >&2
  exit 1
fi
echo "==> Verified qwen4 architecture and pre-tokenizer support in source tree."

CMAKE_FLAGS=(
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_CUDA_ARCHITECTURES=75
  -DGGML_CUDA=ON
  -DGGML_CUDA_FA=ON
  -DGGML_CUDA_FA_ALL_QUANTS=ON
  -DGGML_CUDA_FORCE_MMQ=ON
  -DGGML_CUDA_GRAPHS=ON
  -DGGML_NATIVE=OFF
  -DGGML_AVX2=ON
  -DGGML_FMA=ON
  -DGGML_F16C=ON
  -DGGML_AVX_VNNI=OFF
  -DGGML_AVX512=OFF
  -DGGML_LTO=ON
  -DLLAMA_CURL=OFF
  -DLLAMA_BUILD_TESTS=OFF
  -DLLAMA_BUILD_EXAMPLES=OFF
  -DLLAMA_BUILD_TOOLS=ON
  -DLLAMA_BUILD_SERVER=ON
)

cmake -S "${BUILD_DIR}/src" -B "${BUILD_DIR}/build" -G Ninja "${CMAKE_FLAGS[@]}"

cmake --build "${BUILD_DIR}/build" --target llama-server llama-cli -j "${JOBS}"

STAGE="${BUILD_DIR}/stage"
mkdir -p "${STAGE}"

cp -a "${BUILD_DIR}/build/bin/llama-server" "${STAGE}/"
cp -a "${BUILD_DIR}/build/bin/llama-cli" "${STAGE}/"

# Copy shared libraries built by llama.cpp (libggml*, libllama*, libmtmd*)
find "${BUILD_DIR}/build/bin" -maxdepth 1 \( -type f -o -type l \) -name "lib*.so*" -exec cp -a {} "${STAGE}/" \;

# Verify required artifacts are present before stripping
for pattern in "llama-server" "llama-cli" "libggml*.so*" "libllama*.so*" "libmtmd*.so*"; do
  if ! compgen -G "${STAGE}/${pattern}" > /dev/null; then
    echo "ERROR: Expected artifact matching '${pattern}' not found in ${STAGE}" >&2
    ls -la "${BUILD_DIR}/build/bin" >&2
    exit 1
  fi
done

echo "==> Staged size before strip:"
du -sh "${STAGE}"

# Strip debug symbols to shrink download size on Kaggle
find "${STAGE}" -maxdepth 1 -type f \( -name "llama-*" -o -name "*.so*" \) -exec strip --strip-unneeded {} +

echo "==> Staged files after strip:"
ls -lh "${STAGE}"
du -sh "${STAGE}"

NVCC_VERSION="$(nvcc --version | tr '\n' ' ' | sed 's/  */ /g; s/ $//')"

cat > "${STAGE}/BUILD_INFO.txt" <<EOF
repo=ggml-org/llama.cpp
ref=${LLAMA_REF}
commit=${COMMIT_SHA}
commit_full=${COMMIT_FULL}
commit_date=${COMMIT_DATE}
build_date_utc=${BUILD_DATE_UTC}
cuda_arch=sm_75 (NVIDIA Tesla T4 / Turing)
nvcc=${NVCC_VERSION}
cmake_flags=${CMAKE_FLAGS[*]}
EOF

ARCHIVE="${DIST_DIR}/llama-bin-t4-sm75.tgz"
tar -C "${STAGE}" -czf "${ARCHIVE}" .
cp "${STAGE}/BUILD_INFO.txt" "${DIST_DIR}/BUILD_INFO.txt"

(cd "${DIST_DIR}" && sha256sum "llama-bin-t4-sm75.tgz" > SHA256SUMS.txt)

echo "==> Done! Output files:"
ls -lh "${DIST_DIR}"
cat "${DIST_DIR}/BUILD_INFO.txt"
cat "${DIST_DIR}/SHA256SUMS.txt"
