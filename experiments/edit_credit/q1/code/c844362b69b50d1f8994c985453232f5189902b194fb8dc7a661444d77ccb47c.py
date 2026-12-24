import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardsigmoid_mean_kernel(X, OUT, NROWS, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = X + pid.to(tl.int64) * NROWS
    total = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    for start in range(0, NROWS, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < NROWS
        x = tl.load(base + offs, mask=mask, other=0.0)
        hs = tl.clamp(x + 3.0, 0.0, 6.0) * (1.0 / 6.0)
        total += tl.where(mask, hs, 0.0)
    out = tl.sum(total) * (1.0 / NROWS)
    tl.store(OUT + pid, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        n = x.numel()
        if len(shape) == 4:
            batch, channels, height, width = shape
            hw = height * width
            n_rows = batch * channels
        else:
            # General fallback: treat last two dims as reduction dims.
            hw = shape[-1] * shape[-2]
            n_rows = n // hw
        out = torch.empty((n_rows,), device=x.device, dtype=x.dtype)
        x = x.contiguous()
        BLOCK_SIZE = 1024
        if n_rows <= 65535:
            grid = (n_rows,)
        else:
            grid = (1,)
        _hardsigmoid_mean_kernel[grid](x, out, hw, BLOCK_SIZE=BLOCK_SIZE)
        if len(shape) == 4:
            out = out.view(batch, channels)
        else:
            out = out.view(*shape[:-2])
        return out
