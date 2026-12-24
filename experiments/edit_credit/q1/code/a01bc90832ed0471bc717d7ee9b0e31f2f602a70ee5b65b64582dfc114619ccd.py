import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_not_mse_kernel(x_ptr, y_ptr, out_ptr, n_elem, block_size: tl.constexpr):
    """Single reduction over the flattened tensors.

    Computes loss = mean((x - y)^2) (MSELoss, reduction='mean') and writes
    out_ptr = (loss == 0) as an int8 0-dim tensor (logical_not of the loss).
    The whole operator runs in Triton; no Python scalar round-trip.
    """
    acc = tl.zeros((), tl.float32)
    for start in range(0, n_elem, block_size):
        offs = start + tl.arange(0, block_size)
        mask = offs < n_elem
        xv = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        yv = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        d = xv - yv
        acc += tl.sum(d * d)
    loss = acc / n_elem
    result = (loss == 0.0).to(tl.int8)
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        pred = predictions.contiguous()
        tgt = targets.contiguous()
        n_elem = pred.numel()
        dev = pred.device

        out = torch.empty((), device=dev, dtype=torch.int8)
        _logical_not_mse_kernel[(1,)](pred, tgt, out, n_elem, block_size=1024)
        return out.to(torch.bool)
