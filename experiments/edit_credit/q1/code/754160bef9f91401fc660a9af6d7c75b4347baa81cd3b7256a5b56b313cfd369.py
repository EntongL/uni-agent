import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_reduce_kernel(x_ptr, y_ptr, out_ptr, n_elem, block_size: tl.constexpr):
    """Reduce mean of (x - y)^2 over the flattened tensor into out_ptr (a float32 scalar)."""
    pid = tl.program_id(0)
    block_start = pid * block_size
    offs = block_start + tl.arange(0, block_size)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    d = x - y
    sq = d * d
    tl.atomic_add(out_ptr, tl.sum(sq))


@triton.jit
def _logical_not_scalar_kernel(scalar_ptr, out_ptr):
    """Write out_ptr = (scalar == 0) as an int8 0-dim tensor."""
    val = tl.load(scalar_ptr)
    result = (val == 0.0).to(tl.int8)
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        pred = predictions.contiguous()
        tgt = targets.contiguous()
        n_elem = pred.numel()
        dev = pred.device

        # Accumulate sum of squared differences.
        acc = torch.zeros(1, device=dev, dtype=torch.float32)
        block_size = 1024
        nblocks = triton.cdiv(n_elem, block_size)
        _mse_reduce_kernel[(nblocks,)](pred, tgt, acc, n_elem, block_size=block_size)

        # loss = sum / n  (MSELoss default reduction='mean')
        loss = (acc[0] / float(n_elem)).item()

        # logical_not(loss): a 0-dim bool tensor, True iff loss == 0.
        out = torch.zeros((), device=dev, dtype=torch.int8)
        scalar_t = torch.tensor(loss, device=dev, dtype=torch.float32)
        _logical_not_scalar_kernel[(1,)](scalar_t, out)

        return out.to(torch.bool)
