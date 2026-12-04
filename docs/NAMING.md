# E0.5 implementation and checkpoint compatibility

The public Python package exposes both the **Mixture-of-Geometry (`K=2`)** model and the **single-backbone (`K=1`)** model under `e05`:

```python
from e05 import E05, E05MoG, create_e05, create_e05_mog
```

| Model | Class / Factory | Hydra target | Checkpoint format | Scope |
|---|---|---|---|---|
| **E0.5 MoG (`K=2`)** | `E05MoG` / `create_e05_mog` | `e05.create_e05_mog` | `e05_mog` | Dual-backbone Mixture-of-Geometry architecture and real-robot training/inference |
| **E0.5 (`K=1`, v1)** | `E05` / `create_e05` | `e05.create_e05` | `e05` | Single-backbone release (RoboTwin 109k, embodied-pretrained VGGT, real-robot adaptation) |

Implementation and shared components live under `src/e05/`. Experimental variants outside this release scope are not distributed.

## Checkpoint and config compatibility

Original checkpoint files remain unmodified to preserve file-level SHA-256 digests. `src/e05/checkpoint_compat.py` translates legacy serialized identifiers and saved configuration paths at load time:

- Format `"action_vggt_lang_recon_fastwam"` → `"e05"` (`e05.create_e05`)
- Format `"action_vggt_moe_recon_fastwam"` → `"e05_mog"` (`e05.create_e05_mog`)
- Bridge metadata keys (`fastwam_width`, `fastwam_num_heads`, `vggt_to_fastwam`) → (`e05_width`, `e05_num_heads`, `vggt_to_e05`)

New checkpoints saved by `E05` and `E05MoG` use the native `"e05"` / `"e05_mog"` formats and E05 metadata names. Upstream license and copyright attribution remain in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
