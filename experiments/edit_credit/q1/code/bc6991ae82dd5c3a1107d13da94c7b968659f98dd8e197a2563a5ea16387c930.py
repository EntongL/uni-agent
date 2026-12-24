import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr,
    out_ptr,
    mean_ptr,
    batch_size,
    cols,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    base = x_ptr + pid * cols
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, cols, BLOCK):
        idx = start + offs
        m = idx < cols
        v = tl.load(base + idx, mask=m, other=0.0)
        acc += v.to(tl.float32)
    total = tl.sum(acc, axis=0)
    mean_val = total / cols
    mean_param = tl.load(mean_ptr)
    tl.store(out_ptr + pid, mean_val + mean_param)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean_dim = mean_dim

    def forward(self, x):
        ndim = x.dim()
        assert self.mean_dim < ndim
        batch_size = x.shape[0]
        cols = int(torch.numel(x)) // batch_size
        out = torch.empty((batch_size,), device=x.device, dtype=x.dtype)
        mean_param = torch.zeros((), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        _flatten_mean_kernel[(batch_size,)](
            x, out, mean_param, batch_size, cols, BLOCK=BLOCK
        )
        return out
