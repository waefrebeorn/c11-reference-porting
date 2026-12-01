---
name: c11-reference-porting
description: Use when porting a PyTorch model to C11. Gate by gate, oracle-adjudicated.
---

# C11 reference porting

Port a reference implementation to C11 without ever guessing what "correct" means. Every unit gets a
gate that compares against captured ground truth, and every tripped gate gets adjudicated against a
more accurate oracle instead of a loosened threshold.

This is the workflow that produced verified `x_embedder`, block-0 MLP, block-0 GatedLinearAttention,
the full `SanaVideo2Block`, and `GatedSoftmaxAttention` in WuBuMM. It generalises to H3, Kokoro, RVC
and anything else with a PyTorch original.

## The non-negotiables

1. **Capture from the real call site.** Hook the module inside a real forward pass
   (`register_forward_pre_hook` / `register_forward_hook`) and export the tensor the model actually
   feeds it. Never rebuild the input yourself "the same way" — the dataflow usually contains machinery
   you have not modelled yet, and a rebuilt input tests your assumptions rather than the reference.
2. **Self-verify the capture before trusting it.** Replay the unit's math in the capture script and
   compare to the module's own output. If they differ, refuse to write the artifacts. A capture that
   cannot reproduce its own module is a fiction, and every gate downstream then measures the fiction.
3. **Derive every shape from artifact file sizes.** `C = b_down.count`, `T = out_ref.count / C`,
   `H = probs.count / (T*T)`. On mismatch, refuse to run. This has caught more real bugs than any test.
4. **Read metadata for whatever sizes cannot express.** When q/k/v/proj are all square in `d_model`,
   the head count is not recoverable from any tensor. Read it from the capture's `meta.json`; never
   assume it from the config name or from another model's convention.
5. **Export in float64 anything the reference computes in float64.** Complex RoPE is double in the
   reference; exporting float32 angles injects avoidable error. Same for any accumulator the reference
   upcast deliberately.
6. **Exercise the path, do not satisfy it.** Zero text embeddings collapse cross-attention k/v to a
   broadcast bias — a gate on that cannot fail. Use seeded random conditioning and check the resulting
   spread (`probs.max()`, `gate.mean()`, `cross_delta.std()`) is non-degenerate.
7. **Gate every stage, not just the end.** A single end-to-end cosine tells you that something is
   wrong; stage gates tell you which line.
8. **cos >= 0.999999 AND rel_L2 <= 1e-6**, never an absolute max_abs threshold. Absolute error is
   meaningless across tensors of different scale: the same unit produced `max_abs` 0.31 on
   `pre_onorm` and 5.5e-04 on a std-45 delta while every stage was green.
9. **Never loosen a tolerance to make a gate pass.** When a gate trips, recompute in float64 from the
   exported fp32 weights and measure both implementations against that truth.
10. **Gate against an oracle at least as accurate as the port.** A double-precision port compared to an
    fp32 reference is measuring the reference's rounding error. Export the float64 oracle at capture
    time (`probs_true.f64`, `out_true.f64`) and gate on it; treat the fp32 comparison as informational.
    The oracle can be generated after the fact from the already-exported fp32 weights (an audit
    script that recomputes in float64), so recovering from this costs one small run, not a re-capture.
11. **One implementation per concept.** When a second gate needs the same math, extract it to a header
    and refactor the first gate onto it — then re-run the first gate and confirm identical numbers.
    Two copies that must agree is a future bug.
12. **Split by responsibility, header-only, C11.** `nn_ops.h` (linear / LayerNorm / RMSNorm / SiLU),
    plus one header per unit (`gla.h`, `cross.h`, `swiglu.h`, `softmax_attn.h`). Minimal includes, no
    god headers, no globals.

## Procedure

1. **Read the reference at the call site, not just the class.** Find how the model invokes the unit.
   In Sana-Video 2.0 the inference path never calls a whole block: it calls `forward_attn_sublayer` /
   `forward_mlp_sublayer` with a `hidden` produced by `BlockAttentionResidual.attend_buffer`. A gate on
   `blk(...)` is still a valid unit gate, but it is not the model's dataflow — know which one you built.
2. **Hunt the constants.** They are rarely uniform. Attention RMSNorm uses eps 1e-5 while cross-attn
   uses 1e-6 in the same model. Verification tags on every one.
3. **Write the capture** into `D:/AI/models/<model>/ref_activations/<unit>/`, dumping every weight,
   every input, every intermediate, plus `meta.json` with the scalars that sizes cannot carry.
4. **Write the C11 unit** as a header with a `*_params` struct, a `*_stages` struct holding every
   intermediate, and a `*_forward` that fills them. Caller owns nothing; `*_free` releases everything.
5. **Write the gate** (`src/<model>/<unit>_parity.c`): read artifacts, derive shapes, run the unit,
   `f32_gate` every stage, print `PARITY OK` / `PARITY FAIL`, exit non-zero on failure, and support
   `argv[2]` (and beyond) to dump the port's outputs for auditing.
6. **On a trip, adjudicate.** Write `tools/<model>_audit_<unit>.py` in numpy float64 and print
   reference-vs-truth and port-vs-truth. Only then decide whether the port or the metric is wrong.
7. **Record the result** in `knowledge/<model>/<doc>.md` with the exact numbers, the constants, and any
   layout traps discovered. Include the float64 adjudication ratio.

## Build and run (this machine)

```bash
GCC=/c/msys64/mingw64/bin/gcc.exe     # plain `gcc` is absent from non-login shells
cd /c/Users/eman5/WuBuMM/src/sana
$GCC -std=c11 -O2 -Wall -Wextra -o ../../build/<unit>_parity.exe <unit>_parity.c -lm
cd /c/Users/eman5/WuBuMM && ./build/<unit>_parity.exe "D:/AI/models/.../<unit>"
```

Python must be the D: venv — `python3` on PATH has no numpy:

```bash
PY="D:/venvs/sana/Scripts/python.exe"
HF_HOME="D:/AI/hf_cache" OMP_NUM_THREADS=8 PYTHONPATH="C:/Users/eman5/code/Sana" "$PY" capture_<unit>.py
```

Model construction takes ~5 minutes (5B params, fp32, CPU); run captures in the background and note the
log path, because stdout is block-buffered when redirected.

## Traps that have actually bitten

| Symptom | Cause |
| --- | --- |
| `mat1 and mat2 shapes cannot be multiplied (300x2304 and 2560x5120)` | Blocks receive `y_embedder(y)` (d_model), not the raw text embedding |
| Gate fails with `max_abs 5.5e-04` while cos is 1.000000000 | Absolute threshold on a high-std tensor; use `rel_L2` |
| Gate fails at `rel_L2 1.1e-06`, cos 1.0 | Gating a double port against an fp32 oracle: the oracle's own error. Export the float64 truth |
| RoPE silently mis-indexed | The table is `(1, 1, T, R)` complex128 broadcast across heads, not per-head fp32 |
| `RuntimeError: Can't call numpy() on Tensor that requires grad` | Dumping `nn.Parameter`; add `.detach()` |
| `bash: gcc: command not found` in a background shell | PATH not inherited; pin `/c/msys64/mingw64/bin/gcc.exe` |
| `ModuleNotFoundError: numpy` | Wrong interpreter; use `D:/venvs/sana/Scripts/python.exe` |
| Reliable `fork: Permission denied` from a spawn | Transient Windows bash issue; the job usually survives — poll and read the log |

## What "done" means

Not "it compiles", not "cos is close". Done is: a runtime artifact, every stage at cos >= 0.999999 and
rel_L2 <= 1e-6 against an oracle at least as accurate as the port, the float64 adjudication recorded,
and the unit's numbers written into the knowledge doc with the exact constants used.
