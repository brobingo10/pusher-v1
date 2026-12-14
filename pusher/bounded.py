"""Keep the pinned calculator and recompute activations only on large force cells."""

import torch
from torch.utils.checkpoint import checkpoint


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


def bounded(calc, threshold=115_000):
    rep = calc.model.readout_fn.representation
    for layers, position, max_size in [
        (rep.interactions, 3, threshold),
        (rep.products, 0, 900 if threshold else 0),
        (rep.edge_updates, 2, threshold),
    ]:
        for i, layer in enumerate(layers):
            if layer.training or any(v.requires_grad for v in layer.parameters()):
                raise ValueError("Expected the frozen TACE-OAM-L calculator")
            layers[i] = BoundedLayer(layer, max_size, position, layers is rep.interactions).eval()
    return calc
