<div align="center">

# Nicolás Pachón 

**Systems & AI Engineer · Bogotá, Colombia**

*Building fast, private, local-first AI on modest hardware — no cloud APIs, no heavy runtimes.*

![C99](https://img.shields.io/badge/C99-00599C?style=flat-square&logo=c&logoColor=white)
![AVX2 / SIMD](https://img.shields.io/badge/AVX2%20%2F%20SIMD-111111?style=flat-square&logo=intel&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Linux](https://img.shields.io/badge/Linux-222222?style=flat-square&logo=linux&logoColor=white)

</div>

---

### What I Build

I work at the intersection of **low-level systems programming** and **local neural inference**. Instead of wrapping external APIs, I prefer tearing models down to the metal—writing custom kernels, quantization pipelines, and deterministic execution loops from scratch.

* **[RELIC-Project](https://gitlab.com/relic-group3/RELIC-project)** — A zero-dependency neural inference and agentic execution engine written in **plain C99**. Built around `mmap` weight streaming, low-bit quantization (`Q4_0`, ternary `TL2`), `AVX2/FMA` kernels, Radix KV caching, speculative decoding, and sandboxed local verification.
* **From-Scratch Deep Learning** — Full rebuilds of modern language models in pure PyTorch to understand every tensor operation before porting it to C.

---

### Core Focus

```text
├── Inference Engines     → Plain C99, zero-copy mmap, RAM-first architectures
├── Low-Bit Compute       → SIMD/AVX2, FWHT rotations, LUT-based matvec (TL2 / Q4_0)
├── Local Agents          → Deterministic grammar masking, Radix KV, Landlock/sandboxed loops
└── Philosophy            → Measurable benchmarks over hype; private AI that runs anywhere
