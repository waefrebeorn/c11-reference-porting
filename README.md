# c11-reference-porting

An agent skill for porting PyTorch models to C11 without ever guessing what "correct" means.

Every unit gets a gate that compares against **captured** ground truth, and every tripped gate gets
**adjudicated against a more accurate oracle** instead of a loosened threshold.

Proven on WuBuMM's Sana-Video 2.0 port — `x_embedder`, block-0 MLP, block-0 GatedLinearAttention,
the full `SanaVideo2Block` (8 stages green), and `GatedSoftmaxAttention` (10×256 heads, own RoPE table).

## Install

Hermes Agent:

```bash
cp -r c11-reference-porting ~/AppData/Local/hermes/profiles/<profile>/skills/
```

Claude Code / other skill-aware agents: drop the directory anywhere the agent scans for `SKILL.md`,
or point the agent at `SKILL.md` directly — it is self-contained and has no dependencies.

## What makes it different from "port it and compare outputs"

| Usual practice | Why it fails here | What this skill does instead |
| --- | --- | --- |
| Rebuild the unit's input by hand | The real dataflow usually has machinery you have not modelled yet | Hook the module inside a real forward pass and export the tensor it actually received |
| Compare one end-to-end cosine | Tells you *something* broke, not *what* | Stage-by-stage gates on every intermediate |
| Threshold on `max_abs` | Meaningless across tensors of different scale — 0.31 and 5.5e-04 in the same unit, both green | `cos >= 0.999999` **and** `rel_L2 <= 1e-6` |
| Loosen the tolerance when a gate trips | Hides a real bug, or invents one that is not there | Recompute in float64 and measure *both* implementations against that truth |
| Gate a double port against an fp32 reference | You measure the reference's rounding error | Export a float64 oracle at capture time and gate on it |

## The core loop

1. Read the reference **at the call site**, not just the class.
2. Capture weights, inputs, intermediates and metadata from a real forward pass; replay the math in the
   capture script and **refuse to write** if it does not reproduce the module exactly.
3. Derive shapes from artifact file sizes; refuse to run on mismatch.
4. Implement one header per unit — params struct, stages struct, forward, free.
5. Gate every stage. Dump the port's outputs for audit.
6. On a trip, adjudicate in float64. Never touch the threshold.
7. Write the numbers, the constants and the layout traps into the project's knowledge doc.

## License

MIT — see `LICENSE`.
