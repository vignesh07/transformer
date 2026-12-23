# transformer

A **zero-`unsafe` Transformer training engine & online neural lossless compressor** written from scratch in [Blood](https://github.com/anomalyco/blood) — zero external ML libraries, zero FFI, zero pretrained weights.

Unlike inference-only GGUF runners, `transformer` implements **full analytical backpropagation, sparse + vectorized AdamW, gradient clipping, autoregressive sampling, and finite-difference gradient verification** directly in safe Blood:

1. **Standalone Blood Transformer library** (`src/math.blood` + `src/model.blood`, zero dependency on compression): Pre-RMSNorm, Multi-Head Causal Self-Attention with RoPE + learned relative attention bias + Transformer-XL sliding KV cache, SwiGLU FFN, multi-order differentiable N-gram embeddings with sparse per-row AdamW, and autoregressive byte generation.
2. **Online neural lossless compressor** (`src/arith.blood` + `src/codec.blood`): trains the Transformer *from random weights on the fly while reading a file* — **beating `gzip -9`, `bzip2 -9`, `zstd -19`, and `xz -9`** on compression ratio with SHA-256 bit-exact roundtrip verification.

---

## Why Blood?

This project leans directly into Blood's core language primitives:

- **Zero-`unsafe` NEON SIMD (`std.simd.f32x8`)**: A 4×16 register-blocked matrix multiply (`gemm_nn_rows` / `gemm_nn_par`) hits **262 GFLOPS** across 10 cores on Apple M5 with compiler-checked slice bounds.
- **Bit-exact parallel determinism (`std.tasks.PoolTasks` vs `std.tasks.Tasks.Deterministic`)**: Every GEMM output row accumulates strictly in `k = 0..K` order, so 10-core `PoolTasks` and single-fiber `Tasks.Deterministic` produce **bit-for-bit identical floating-point weights and identical compressed `.blz` bitstreams** — eliminating the #1 failure mode of parallel neural arithmetic coding.
- **Scoped `std.mem.Arena` scratchpads**: Temporary backward activations and transposed weight buffers allocate in a lexically scoped `Arena` and disappear immediately on scope exit with zero GC.
- **Refinement types (`where`)**: The 32-bit Witten–Neal–Cleary arithmetic coder proves every quantized symbol frequency satisfies `type ProbFreq = u32 where self >= 1 && self <= 65536`, statically ruling out zero-probability coder traps.

---

## Architecture

```
Input bytes (0..255 + BOS=256)
  │
  ▼
Multi-Order Differentiable N-gram Embeddings (1/2/3/4-gram, sparse per-row AdamW)
  │
  ▼  × N layers
┌──────────────────────────────────────────────────────────────────────────┐
│ Pre-RMSNorm → Multi-Head Causal Self-Attention                           │
│               (RoPE + Learned Relative Bias + Transformer-XL KV Cache)   │
│               → Residual                                                 │
│ Pre-RMSNorm → SwiGLU FFN (W_gate, W_up, W_down) → Residual               │
└──────────────────────────────────────────────────────────────────────────┘
  │
  ▼
Final RMSNorm → Linear LM Head (D → 256) + Bias → Softmax
  │
  ├──► Autoregressive Sampling (`train` / `Transformer.generate_bytes`)
  └──► Refinement-Typed 32-bit Arithmetic Coder (`compress` / `decompress`)
```

### Module Layout

| File | Namespace | Role |
|---|---|---|
| `src/math.blood` | `transformer.math` | Zero-`unsafe` 4×16 SIMD GEMM, RMSNorm, SwiGLU, RoPE, Softmax, vectorized AdamW |
| `src/model.blood` | `transformer.model` | Standalone byte-level Transformer, KV cache, exact backprop, sparse AdamW, `generate_bytes`, finite-difference grad check |
| `src/arith.blood` | `transformer.arith` | Refinement-typed (`ProbFreq`) 32-bit Witten–Neal–Cleary arithmetic encoder & decoder |
| `src/codec.blood` | `transformer.codec` | `.blz` (`BLZ1`) online neural compressor/decompressor with SHA-256 verification |
| `src/main.blood` | `transformer` | CLI (`train`, `compress`, `decompress`, `bench`, `bench-gemm`) |

> **Only want the Transformer?** `src/math.blood` and `src/model.blood` have zero dependency on `arith` or `codec`.

---

## Benchmarks (Apple M5, 10-core CPU, 24 GB RAM, macOS arm64)

Built with `blood build --opt 3 --lto thin` (zero FFI, pure CPU NEON SIMD).

### 1. Zero-`unsafe` NEON SIMD GEMM (`M=128, K=256, N=256`, 200 iters)

| Mode | Throughput | Bit-exact vs 1-core |
|---|---|---|
| `PoolTasks` (10 cores) | **262.36 GFLOPS** | `true` |

### 2. Online Lossless Compression vs. Classical Compressors

Zero pretrained weights — both compressor and decompressor start from the same deterministic random seed and train online byte-by-byte as they read the file. Every run verified bit-exact (`SHA-256` + byte-by-byte equality).

#### Blood `std.sig` (522,758 bytes — ships with every Blood toolchain)

| Compressor | Compressed Size | Ratio | Bits / Byte | Speed (comp / decomp) |
|---|---:|---:|---:|---|
| `gzip -9` | 92,802 B | 17.75% | 1.420 bpb | — |
| `zstd -19` | 79,635 B | 15.23% | 1.219 bpb | — |
| `xz -9` | 77,056 B | 14.74% | 1.179 bpb | — |
| `bzip2 -9` | 75,395 B | 14.42% | 1.154 bpb | — |
| **`transformer --fast`** (2L, d=96) | **69,965 B** | **13.38%** | **1.071 bpb** | 32.3 / 32.1 KB/s (15.8s) |
| **`transformer --default`** (2L, d=128) | **69,851 B** | **13.36%** | **1.069 bpb** | 22.6 / 22.5 KB/s (22.6s) |

#### Blood `pkg.sig` (first 524,288 bytes)

| Compressor | Compressed Size | Ratio | Bits / Byte | Speed (comp / decomp) |
|---|---:|---:|---:|---|
| `gzip -9` | 103,872 B | 19.81% | 1.585 bpb | — |
| `zstd -19` | 92,689 B | 17.68% | 1.414 bpb | — |
| `xz -9` | 90,456 B | 17.25% | 1.380 bpb | — |
| `bzip2 -9` | 89,693 B | 17.11% | 1.369 bpb | — |
| **`transformer --fast`** (2L, d=96) | **83,311 B** | **15.89%** | **1.271 bpb** | 32.1 / 32.2 KB/s (15.9s) |
| **`transformer --default`** (2L, d=128) | **83,154 B** | **15.86%** | **1.269 bpb** | 22.5 / 22.5 KB/s (22.7s) |

### 3. Single-Epoch Scratch Training & Generation (`std.sig`, 15.8s on CPU)

```text
$ ./transformer train ~/.blood/default/share/skill/std.sig --fast --epochs 1 --gen 240 --prompt "fn std.simd.f32x8."
Training Transformer [fast] dense_params=235328 total_params=2987840 on 522758 bytes (1 epochs)...
  epoch 1/1 | steps=4084 | avg_loss=0.739 nats (1.066 bpb) | elapsed=15.77s

--- Sampled Output (240 bytes, temp=0.7) ---
fn std.simd.f32x8.to_fd_fo_ss_mal(caddr: std.Storable)
fn std.hot.try_box_str(file: u32, priv byte: str) -> std.Storable from { f }, ReadWriteCreateNew }
struct ws.TraceSpreateNew, pub key: str) -> str from { f }) -> str from { f })
const std.os.TraceCStateC
------------------------------------
```

---

## Why Online Training Needed Different Tuning Than Offline Pretraining

Three empirical lessons made the difference between 4.3 bpb and beating `bzip2`/`xz`/`zstd` at 1.07 bpb:

1. **Zero first-moment momentum (`beta1 = 0.0`)**: Online compression sees every byte once across a non-stationary stream; high momentum (`0.7–0.9`) overshoots local distribution shifts, while pure RMSProp-style AdamW (`beta1 = 0.0, beta2 = 0.99`) adapts sharply.
2. **Full-line BPTT spans (`seg_len = 32`)**: Because Transformer-XL past KV caches are detached, short segments (`seg_len = 4`) starve `W_k` and `W_v` of gradients beyond 3 bytes. Raising `seg_len` to 32 lets keys/values train across full lines and clauses so induction heads form rapidly.
3. **Sparse per-row AdamW for N-gram embeddings**: Only active rows touched in a segment update, preventing weight decay from erasing rare identifiers seen tens of kilobytes earlier while keeping embedding update cost near zero.

---

## Quick Start

Requires the [Blood toolchain](https://github.com/anomalyco/blood) (`v0.0.19+`).

### Use as a Blood package

```bash
blood pkg add github:vignesh07/transformer@v0.1.0
```

### Build, test, and reproduce benchmarks locally

```bash
git clone https://github.com/vignesh07/transformer.git
cd transformer

# Typecheck, lint (0 findings), and run all 4 unit test suites
# (GEMM bit-exactness, 12-tensor finite-difference grad check, arithmetic coder, PoolTasks vs Deterministic codec)
blood load .
blood check
blood lint
blood test

# Build optimized native binary
blood build --opt 3 --lto thin -o ./transformer

# 1. NEON SIMD GEMM benchmark
./transformer bench-gemm

# 2. Reproduce the compression benchmark on Blood's own stdlib signatures (~16s on Apple Silicon)
./transformer bench --fast ~/.blood/default/share/skill/std.sig
# Verify identical behavior under Blood's deterministic fiber scheduler:
./transformer bench --fast ~/.blood/default/share/skill/std.sig --deterministic

# 3. Train from scratch on any file and sample generated text
./transformer train ~/.blood/default/share/skill/std.sig --fast --epochs 1 --gen 240 --prompt "fn std.simd.f32x8."

# 4. Compress & decompress any file (SHA-256 verified)
./transformer compress --default input.txt input.blz
./transformer decompress input.blz restored.txt
```

---

## License

MIT
