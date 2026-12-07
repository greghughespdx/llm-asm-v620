# Run Qwen4-35B-A3B on one gfx1030 GPU

This hybrid runs the complete Qwen4 text model through llama.cpp and GGML.
Two x86-64 assembly routines from llm.asm select per-layer embedding (PLE)
rows and expand 128-element IQ4_NL rows into floats. A HIP kernel normalizes
the four 2,048-element residual streams during single-token decode. It handles
plain and weighted RMS normalization on gfx1030 in wave32 mode. GGML handles
other shapes, data types, layouts and operations. The GPU kernel is written
in HIP C++ and compiled to native code.

## Build on Linux x86-64

Use Bash, Git, NASM, CMake 3.21 or newer, a C/C++17 compiler, and ROCm 6.3
or newer with hipBLAS and rocBLAS. The assembly needs the base x86-64
instruction set, including SSE2. Start in this directory with ROCm on PATH.
These commands create a fresh build under a temporary directory.

```bash
set -euo pipefail
kernel_dir="$PWD"
work=$(mktemp -d)
src="$work/llama.cpp"
build="$work/build"
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"

git clone --depth 1 --branch b12987 https://github.com/ggml-org/llama.cpp.git "$src"
test "$(git -C "$src" rev-parse HEAD)" = ef708d40d279b64536dc80cbdcd039ae28bbafda

nasm -f elf64 "$kernel_dir/qwen4_ple_rows.asm" -o "$work/ple_rows.o"
nasm -f elf64 "$kernel_dir/qwen4_ple_iq4nl.asm" -o "$work/ple_iq4nl.o"
patches=("$kernel_dir/llama-b12987-ple.patch"
         "$kernel_dir/llama-b12987-ple-iq4.patch"
         "$kernel_dir/llama-b12987-rms.patch")
git -C "$src" apply --check "${patches[@]}"
git -C "$src" apply "${patches[@]}"
cp "$kernel_dir/qwen4_rms_norm_gfx1030.cuh" "$src/ggml/src/ggml-cuda/"

cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_HIP=ON -DGGML_HIP_RCCL=OFF -DGGML_BACKEND_DL=OFF \
  -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" -DCMAKE_HIP_ARCHITECTURES=gfx1030 \
  -DLLAMA_QWEN4_PLE_OBJECT="$work/ple_rows.o" \
  -DLLAMA_QWEN4_PLE_IQ4_OBJECT="$work/ple_iq4nl.o"
cmake --build "$build" --config Release --target llama --parallel 4
export LD_LIBRARY_PATH="$build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

## Check both CPU routines

The row selection test checks 160,000 indices against a C implementation.
The row expansion test compares 2,097,152 floats with the pinned GGML decoder
and checks that the routine stays within the output buffer.

```bash
cc "$kernel_dir/test_ple_rows.c" "$work/ple_rows.o" -o "$work/test_rows"
"$work/test_rows"
cc -I"$src/ggml/include" "$kernel_dir/test_ple_iq4nl.c" "$work/ple_iq4nl.o" \
  -L"$build/bin" -lggml-base -o "$work/test_iq4"
"$work/test_iq4"
```

## Compare a model run

Supply the path to a compatible GGUF with its PLE tensor. For a split model,
supply the first numbered shard and keep all shards together. The driver asks
for the PLE tensor in CPU memory and all other weights on the selected GPU.
It requires memory mapping and exactly one visible GPU. Use the ROCm index of
your gfx1030 in place of zero if needed.

```bash
c++ -O2 -std=c++17 -I"$src/include" -I"$src/ggml/include" "$kernel_dir/compare.cpp" \
  -L"$build/bin" -lllama -lggml -lggml-base -o "$work/compare"
export ROCR_VISIBLE_DEVICES=0
model=/absolute/path/to/model.gguf
LLAMA_QWEN4_PLE_TRACE=1 LLM_ASM_TRACE_QWEN4_RMS=1 \
  "$work/compare" "$model" "$work/hybrid.json" 2>"$work/hybrid.log"
grep -F 'llm.asm' "$work/hybrid.log"

LLM_ASM_DISABLE_QWEN4_RMS=1 "$work/compare" "$model" "$work/generic-rms.json"
```

The optional trace records CPU assembly calls and the first custom RMS
dispatch. GPU profilers can identify the kernel by
`qwen4_gfx1030_rms_norm`. The second invocation retains both CPU assembly
routines and selects the generic GPU normalization. To compare the entire
hybrid with stock, build the same pinned source in a clean checkout without
the three patches or assembly objects. Compile and run the same driver with
that checkout's headers and libraries, including its own library search path.

The driver checks for finite logits at every step. Its JSON contains prompt
IDs, 24 greedy output IDs, the first and last logit vectors, prefill time and
the total time for 23 single-token evaluations. Compare token IDs and the
maximum absolute difference in both saved vectors for the same weights and
prompt. One prompt measures agreement on that input. Trace logging adds
overhead, so use separate runs with tracing unset for timing.

## Attribution

The PLE assembly comes from llm.asm, copyright (c) 2026 Alexey Fateev
(alesha-pro), under the repository's MIT license. The model implementation,
GGML operations and HIP backend come from llama.cpp b12987, copyright
(c) 2023-2026 The ggml authors, under the MIT license. Retain the applicable
copyright and permission notices when redistributing either dependency.
[llm.asm license](../../../../LICENSE) and
[pinned llama.cpp license](https://github.com/ggml-org/llama.cpp/blob/ef708d40d279b64536dc80cbdcd039ae28bbafda/LICENSE).
