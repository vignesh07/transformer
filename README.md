# transformer

A byte-level Causal Transformer implemented **from scratch in [Blood](https://github.com/anomalyco/blood)** — zero `unsafe`, zero external ML libraries, zero pretrained weights.

It serves two purposes:
1. **A standalone Transformer library in pure Blood** (`src/math.blood` + `src/model.blood`, with zero dependency on compression): Pre-RMSNorm, Multi-Head Causal Self-Attention with RoPE + learned relative attention bias + Transformer-XL sliding KV cache, SwiGLU FFN, multi-order differentiable N-gram embeddings with sparse per-row AdamW, exact analytical backpropagation (verified via central finite-difference gradient tests), and autoregressive generation.
2. **An online neural lossless compressor showcase** (`src/arith.blood` + `src/codec.blood`) that trains the Transformer *from random weights on the fly while reading a file* — **beating `gzip -9`, `bzip2 -9`, `zstd -19`, and `xz -9`** on compression ratio with SHA-256 bit-exact roundtrip verification.

---

## Highlights — Why Blood?

This project leans directly into Blood's core language features:

- **Zero `unsafe` NEON SIMD (`std.simd.f32x8`)**: A 4×16 register-blocked matrix multiply (`gemm_nn_rows` / `gemm_nn_par`) reaches **262 GFLOPS** across 10 cores on Apple M5 with compiler-checked slice safety.
- **Bit-exact parallel determinism (`std.tasks.PoolTasks` vs `std.tasks.Tasks.Deterministic`)**: Every GEMM output row accumulates in strict `k = 0..K` order, so multi-threaded `PoolTasks` and single-fiber `Tasks.Deterministic` produce **bit-for-bit identical floating-point outputs and identical compressed `.blz` archives** — essential for lossless neural arithmetic coding.
- **Scoped `std.mem.Arena` scratchpads**: Temporary backward-pass activations and transposed weight buffers allocate in a lexically scoped `Arena` and disappear instantaneously at scope exit without garbage collection.
- **Refinement types (`where`)**: The 32-bit Witten–Neal–Cleary arithmetic coder constrains every quantized symbol frequency to `type ProbFreq = u32 where self >= 1 && self <= 65536`, statically ruling out zero-probability traps.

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

### Module Layout (Standalone Transformer vs. Compressor)

| File | Namespace | Role |
|---|---|---|
| `src/math.blood` | `transformer.math` | Zero-`unsafe` 4×16 SIMD GEMM, RMSNorm, SwiGLU, RoPE, Softmax, vectorized AdamW |
| `src/model.blood` | `transformer.model` | Full byte-level Transformer, KV cache, analytical backprop, sparse AdamW, `generate_bytes`, finite-difference grad check |
| `src/arith.blood` | `transformer.arith` | Refinement-typed (`ProbFreq`) 32-bit Witten–Neal–Cleary arithmetic encoder & decoder |
| `src/codec.blood` | `transformer.codec` | `.blz` (`BLZ1`) online neural compressor/decompressor with SHA-256 verification |
| `src/main.blood` | `transformer` | CLI (`train`, `compress`, `decompress`, `bench`, `bench-gemm`) |

> **Only want the Transformer?** `src/math.blood` and `src/model.blood` have zero dependency on `arith` or `codec`.

---

## Benchmarks (Apple M5, 10-core CPU, 24 GB RAM, macOS arm64)

Built with `blood build --opt 3 --lto thin`.

### 1. Zero-`unsafe` NEON SIMD GEMM (`M=128, K=256, N=256`, 200 iters)

| Mode | Throughput | Bit-exact vs 1-core |
|---|---|---|
| `PoolTasks` (10 cores) | **262.36 GFLOPS** | `true` |

### 2. Online Lossless Compression vs. Classical Compressors

Zero pretrained weights — the Transformer initializes randomly and learns the file online from byte 0. Every run verified bit-exact (`SHA-256` + byte-by-byte equality).

#### Blood `std.sig` (522,758 bytes — Blood standard library signatures)

| Compressor | Compressed Size | Ratio | Bits / Byte | Speed (comp / decomp) |
|---|---:|---:|---:|---|
| `gzip -9` | 92,802 B | 17.75% | 1.420 bpb | — |
| `zstd -19` | 79,635 B | 15.23% | 1.219 bpb | — |
| `xz -9` | 77,056 B | 14.74% | 1.179 bpb | — |
| `bzip2 -9` | 75,395 B | 14.42% | 1.154 bpb | — |
| **`transformer --fast`** (2L, d=96) | **69,965 B** | **13.38%** | **1.071 bpb** | 32.3 / 32.1 KB/s (15.8s) |
| **`transformer --default`** (2L, d=128) | **69,851 B** | **13.36%** | **1.069 bpb** | 22.6 / 22.5 KB/s (22.6s) |

#### Blood `pkg.sig` (first 524,288 bytes — Blood package signatures)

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
$ ./transformer train std.sig --fast --epochs 1 --gen 240 --prompt "fn std.simd.f32x8."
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

## Quick Start

Requires the [Blood toolchain](https://github.com/anomalyco/blood) (`v0.0.19+`).

```bash
# Typecheck, lint (0 findings), and run all unit tests
# (GEMM bit-exactness, finite-difference gradient check, arithmetic coder, PoolTasks vs Deterministic codec roundtrip)
blood load .
blood check
blood lint
blood test

# Build optimized native binary
blood build --opt 3 --lto thin -o ./transformer

# Run SIMD GEMM benchmark
./transformer bench-gemm

# Train from scratch on any file and sample generated text
./transformer train path/to/corpus.txt --fast --epochs 2 --gen 300

# Compress & decompress a file (SHA-256 verified)
./transformer compress --default input.txt input.blz
./transformer decompress input.blz restored.txt

# End-to-end compress + decompress + exactness benchmark
./transformer bench --fast input.txt
# Run under Blood's deterministic fiber scheduler instead of thread pool:
./transformer bench --fast input.txt --deterministic
```

---

## License

MIT
