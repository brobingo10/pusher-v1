"""Keep the pinned calculator and recompute activations only on large force cells."""

import torch
from torch.utils.checkpoint import checkpoint

from pusher_model.budget import VRAM_FRACTION
from . import memory


class ReplayInteraction(torch.autograd.Function):
    """Store layer inputs only, including for OEQ ops holding ctx.W directly.

    TACE requests first derivatives by torch.autograd.grad, so reentrant PyTorch
    checkpointing is unsuitable. OEQ stores convolution weights outside of
    save_for_backward, bypassing non-reentrant checkpoint hooks. Replaying the
    frozen layer in backward handles both cases without changing the energy.
    """

    @staticmethod
    def forward(ctx, layer, *inputs):
        ctx.layer = layer
        ctx.values = [x.detach() if isinstance(x, torch.Tensor) else x for x in inputs]
        return layer(*inputs)

    @staticmethod
    def backward(ctx, *grads):
        needs = ctx.needs_input_grad[1:]
        variables = [x.requires_grad_(True) for x, flag in zip(ctx.values, needs) if flag]
        with torch.enable_grad():
            outputs = ctx.layer(*ctx.values)
        pairs = [(v, g) for v, g in zip(outputs, grads) if v is not None and v.requires_grad]
        derivatives = iter(
            torch.autograd.grad(
                [v for v, _ in pairs], variables, grad_outputs=[g for _, g in pairs], allow_unused=True
            )
        )
        return (None, *(next(derivatives) if flag else None for flag in needs))


class BoundedLayer(torch.nn.Module):
    def __init__(self, layer, threshold, position, interaction=False):
        super().__init__()
        self.layer = layer
        self.threshold = threshold
        self.position = position
        self.interaction = interaction

    def forward(self, *inputs):
        if len(inputs[self.position]) <= self.threshold:
            return self.layer(*inputs)
        if self.interaction:
            return ReplayInteraction.apply(self.layer, *inputs)
        return checkpoint(self.layer, *inputs, use_reentrant=False, preserve_rng_state=False)


def check_cuda_graph(batch, threshold, fraction=VRAM_FRACTION):
    """Guard both ASE singles and disjoint batches before allocating TACE activations."""
    device = batch.edge_index.device
    if device.type != "cuda":
        return
    edges = batch.edge_index.shape[1]
    _, required = memory.graph_bytes(batch.num_nodes, edges, threshold)
    available = fraction * memory.cuda_available(device, loaded=True)
    if required > available:
        # The signed-force batcher can retry a smaller batch. A single system
        # must never be truncated, split or marked as a physical failure.
        raise torch.cuda.OutOfMemoryError(
            f"TACE memory preflight for {edges:,} edges estimates {required / 2**30:.1f} GiB "
            f"with {available / 2**30:.1f} GiB budgeted. Resume on a larger/free GPU "
            "or start a new run with a smaller --max-force-sites."
        )


def bounded(calc, threshold=memory.INTERACTION_EDGES, *, fraction=VRAM_FRACTION):
    rep = calc.model.readout_fn.representation
    for layers, position, max_size in [
        (rep.interactions, 3, threshold),
        (rep.products, 0, memory.PRODUCT_SITES if threshold else 0),
        (rep.edge_updates, 2, threshold),
    ]:
        for i, layer in enumerate(layers):
            if layer.training or any(v.requires_grad for v in layer.parameters()):
                raise ValueError("Expected the frozen TACE-OAM-L calculator")
            layers[i] = BoundedLayer(layer, max_size, position, layers is rep.interactions).eval()
    calc.model.register_forward_pre_hook(lambda model, args: check_cuda_graph(args[0], threshold, fraction))
    return calc
