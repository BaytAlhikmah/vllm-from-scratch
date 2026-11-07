# nano-vLLM from scratch

Build nano-vLLM one measured commit at a time.

- `nanovllm/`: engine source only.
- `benchmarks/`: server wrapper, workloads, load generator, measurements, and plots.

Each commit contains only files and logic needed by that stage. Add classes,
methods, fields, and dependencies when that stage uses them. Do not include
inactive features, placeholder implementations, or code for later stages.

The final `nanovllm/` package must match the upstream package exactly:
https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm

Keep benchmark code outside that package. Verify the final match by comparing
all relative file paths and file contents against the pinned upstream revision.

Current state: clean repository structure. No engine or benchmark implementation.
Empty directories exist locally; Git will track them when their first required
source files are added. No placeholder files are used.
