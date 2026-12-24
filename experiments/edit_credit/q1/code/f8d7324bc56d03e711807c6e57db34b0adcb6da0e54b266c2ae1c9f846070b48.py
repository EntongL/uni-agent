import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr,
    mean_ptr,
    out_ptr,
    n_outer,    # number of output rows
    n_inner,    # size of the reduced dim (contiguous elements per row)
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_inner
    vals = tl.load(x_ptr + pid * n_inner + offs, mask=mask, other=0.0)
    acc = tl.sum(vals, axis=0)
    m = tl.load(mean_ptr)
    out = acc / n_inner + m
    tl.store(out_ptr + pid, out)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = self.flatten(x).contiguous()
        shape = list(x.shape)
        mean_dim = self.mean_dim
        if mean_dim < 0:
            mean_dim += len(shape)
        N = shape[mean_dim]
        outer = shape[:mean_dim] + shape[mean_dim + 1:]
        n_outer = 1
        for s in outer:
            n_outer *= s

        out = torch.empty(outer, device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (n_outer,)
        _flatten_mean_kernel[grid](
            x, self.mean, out,
            n_outer, N,
            BLOCK=BLOCK,
        )
        return out
