# Interface for a future shortcut solver

The integration boundary is [ConditionedJointFlow](anharmonic/sampling.py). It is an ordinary `pusher_model.joint_flow.JointFlow` subclass with `folded=False`. The extension requires no edits to Pusher, Portfolio or the data release. Its checkpoint format is `pusher-anharmonic-joint-v1`. The loader checks the force model, manifest, feature schema, joint transform, solver settings, fit status and finite parameters. The default solver stays in the upstream implementation.

## Data path

1. Keep `model.prepare_batch`, `model.encode`, `model.sample_source` and the standard generator stream. `encode_descriptors` uses the unmodified v1 embedding and coordinates. Freeze TACE, set its target property to energy for the probe path and enable position gradients only while acquiring the bank.
2. For one Portfolio call, keep the original encoding cache by mode tuple. A different parent or cell requires a fresh context. A context is independent of the source, flow time and step size. It can be passed to teacher and student evaluations.
3. The joint dict retains every v1 entry and adds the tensors below. For offline training, `probe_batch(cache["tensors"], variant)` selects the appropriate bank. Never expose the target or sample weight as a velocity input.
4. `PESVelocity.forward(batch, state, time)` returns a velocity in the v1 transformed chart. Concatenate any future step-size embedding in a separate implementation, or wrap the velocity in a solver. The conditioning tensors themselves have no solver semantics.

| Key | Shape | Use |
| --- | --- | --- |
| `pes_features` | B × R × 6 | Six invariant asinh channels, or just the first two on the estimated scalar path |
| `pes_axis` | B × R × K | Unit Cartesian RMS ray, expressed in joint coordinates |
| `pes_even`, `pes_odd` | B × R × K | Normalized work-conjugate responses |
| `pes_mask` | B × R | One per available ray, zero on padding or an intentionally disabled bank |

B is batch size, K the padded coefficient count and R the padded eigenspace count. A mixed bank has R = 1. Its per-mode invariants are constructed by the velocity. All state tensors keep the v1 row order, dtype, device and zero padding.

## Solver contract

```python
from pusher_model.joint_flow import transport

# `context` is already encoded. `start` is the original Cartesian source.
def compatible_solver(velocity, batch, scaled_source, *, work):
    return transport(velocity, batch, scaled_source, work=work)

work = {"parent_encoder_evaluations": 1}
coefficients = {}
field = model.integrate(
    context, start, solver=compatible_solver, work=work, coefficients=coefficients
)
```

The supplied function gets the projected source divided by 0.05 Å. It returns the final **transformed state** and adds its evaluation count to `work["network_evaluations"]` if a work dict is supplied. [solve_coefficients](anharmonic/sampling.py) applies the v1 decoding, soft-field caps, fixed transverse factor `(1 - 2/8)**8` and mass centering. It records source, decoded and proposed coefficients. Reusing a context requires `parent_encoder_evaluations=0` on that draw, as in Portfolio. The work dict also records force-probe geometry counts and atom counts separately from neural evaluations.

`solver=None` delegates directly to v1. The alternate-solver hook is exercised by [unit tests](tests/test_velocity.py) with the original transport and a one-call stand-in. A [live CPU check](tests/test_pipeline.py) also encodes two different cell sizes with the trained model. Calling the adapter with the stock transport reproduces every source, decoded coefficient, capped proposal and output field bit for bit. Reuse adds zero probes. No independently trained shortcut is evaluated here. A future combined checkpoint should identify both the solver and conditioner in its run identity. Keep the existing plan and receipt checks.

The [quartic reference](anharmonic/radial.py) is a separate post-transport comparator. Its ray depends on the decoded proposal, so it costs a fresh pair on every draw. Do not reuse that pair across sources or charge it to the primary learned model.

## Reuse the training probes without TACE calls

[features/train-probes.pt](features/train-probes.pt) is an 823 KiB supplement containing just the padded per-eigenspace and mixed banks for the 942 training views, plus their binding metadata. No parent geometry or daughter trajectory is copied into it. The following example works inside `./run`.

```python
import torch
from anharmonic.data import V1
from anharmonic.bank import attach_probes
from anharmonic.sampling import published_checkpoint, read_checkpoint
from anharmonic.velocity import PESVelocity
from train_joint import subset

base = torch.load(
    V1 / "results/joint-cache.pt",
    weights_only=True, map_location="cpu"
)
ckpt = read_checkpoint(published_checkpoint())
variant = ckpt["plan"]["variant"]
data = attach_probes(base, variant)
teacher = PESVelocity(variant=variant)
teacher.load_state_dict(ckpt["modules"]["velocity"], strict=True)
teacher.eval().requires_grad_(False)
batch = subset(data, torch.arange(8))
```

`attach_probes` checks the release, split, labels including order, settings, and the dtype, shape and content of every original joint tensor. It returns a new dict without changing the supplied cache. Use the same indices or permutation for the entire dict. Joining to the shipped cache reproduced all 13 tensors of the primary and mixed training batches exactly. If the base views, directions or coordinate gauges change, regenerate probes on that base before joining. An unrelated training cache must not inherit these measurements by row number.
