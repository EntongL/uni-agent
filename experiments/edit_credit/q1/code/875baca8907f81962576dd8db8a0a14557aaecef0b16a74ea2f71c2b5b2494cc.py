import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_add_kernel(x_ptr, mean_ptr, out_ptr,
                             batch, channels, height, width,
                             mean_dim,
                             BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if mean_dim == 0:
        n = channels * height * width
        base = x_ptr + row * n
        cbase = tl.arange(0, BLOCK)
        acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
        for off in range(0, n, BLOCK):
            m = off + cbase < n
            acc += tl.load(base + off + cbase, mask=m, other=0.0)
        s = tl.sum(acc, axis=0)
        val = s / n + tl.load(mean_ptr)
        tl.store(out_ptr + row, val)
    else:
        n = batch
        base = x_ptr + row
        cbase = tl.arange(0, BLOCK)
        acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
        for off in range(0, n, BLOCK):
            m = off + cbase < n
            acc += tl.load(base + (off + cbase) * (channels * height * width),
                           mask=m, other=0.0)
        s = tl.sum(acc, axis=0)
        val = s / n + tl.load(mean_ptr)
        tl.store(out_ptr + row, val)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        batch, channels, height, width = x.shape
        if self.mean_dim == 0:
            n_out = channels * height * width
        else:
            n_out = batch
        out = torch.empty((n_out,), dtype=x.dtype, device=x.device)
        _flatten_mean_add_kernel[(n_out,)](
            x, self.mean, out,
            batch, channels, height, width,
            self.mean_dim,
            BLOCK=1024,
        )
        return out
