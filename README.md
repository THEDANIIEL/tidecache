# TideCache: a minimal mechanism reference

A dependency-free, CPU-only reference for the cache bookkeeping behind [TideCache](https://arxiv.org/abs/2612.26137): survivor maps across insertions/deletions, exact RoPE displacement correction for cached keys, and DriCo's edit-anchored recomputation set.

This is a *mechanism reproduction*, not a reproduction of the paper's model results. It does not load a DLM, implement transformer KV attention, or measure benchmark accuracy/latency/FLOPs. The authors' official DreamOn infilling implementation is at [mmjinn/TideCache](https://github.com/mmjinn/TideCache); the official repository says its ME-DLM experiments are not included.

## Method in brief

- **DisCo:** if a surviving token moves from snapshot position `i` to current position `j`, rotate its cached post-RoPE key by `j-i`. This exactly fixes the positional phase for unchanged hidden content. Cached values need no positional rotation. Any contextual representation change remains content drift.
- **DriCo:** recompute masks, changed/new tokens, deletion-seam neighbors, and positions within a configurable window of those edit anchors. Periodic full refresh is a serving-schedule responsibility and is not simulated here.

The code uses pairwise RoPE (same mathematical group identity) on tiny vectors. Production model code may use a different coordinate convention or fused kernels; use the authors' implementation for model-level runs.

## Setup and tests

Requires Python 3.10+; no third-party packages.

```bash
python3 -m unittest discover -s tests -v
```

Expected: 4 tests pass. `tests/test_core.py` checks position correction against independently computed RoPE at the destination position (not against the correction helper itself), edit ancestry, active-set windowing, and deletion seams.

## Usage

```python
from tidecache.core import apply_rope, displacement_correct, active_positions

inv_freq = [1.0, 0.1]
raw_key = [0.2, -0.4, 1.0, 0.5]
old_key = apply_rope(raw_key, position=3, inv_freq=inv_freq)
new_key = displacement_correct(old_key, 3, 8, inv_freq)

active = active_positions(
    snapshot=[10, 11, 12],
    current=[10, 99, 11, 12],
    sigma=[0, None, 1, 2],
    mask_id=-1,
    window=1,
)
```

## Limitations and differences from the paper

- Toy vectors and token lists only; no transformer, sampling loop, checkpoints, datasets, or GPU path.
- The implementation returns a set of positions, not layer-wise tensors or model logits.
- It does not reproduce the paper's numerical benchmark claims. FLOP savings, accuracy, and the reported speedups remain unverified here.
- The paper reports experiments on DreamOn and ME-DLM; official released code currently covers DreamOn infilling only.

## Citation

```bibtex
@inproceedings{lee2027tidecache,
  title     = {TideCache: Training-free KV Caching for Insertion-Deletion Editing in Diffusion Language Models},
  author    = {Lee, Dongjin and Lee, Che Hyun and Yoon, Sungroh},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

Paper: https://arxiv.org/abs/2612.26137

## License

Apache-2.0; see `LICENSE`. The reference does not copy code from the authors' repository.
