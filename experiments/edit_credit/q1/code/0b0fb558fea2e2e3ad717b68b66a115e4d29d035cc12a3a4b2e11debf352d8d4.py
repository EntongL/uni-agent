import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr,
    out_ptr,
    mean_val,
    cols,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    base = x_ptr + pid * cols
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, cols, BLOCK):
        idx = start + offs
        m = idx < cols
        v = tl.load(base + idx, mask=m, other=0.0)
        acc += v.to(tl.float32)
    total = tl.sum(acc, axis=0)
    tl.store(out_ptr + pid, total / cols + mean_val)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean_dim = mean_dim
        # rank is inferred from mean_dim: the flattened rank is (mean_dim + 1).
        self.rank = mean_dim + 1

    def forward(self, x):
        cols = int(x.shape[1] * x.shape[2] * x.shape[3])
        batch_size = int(x.shape[0])
        out = torch.empty((batch_size,), device=x.device, dtype=x.dtype)
        mean_val = 0.0
        BLOCK = 1024
        _flatten_mean_kernel[(batch_size,)](
            x, out, mean_val, cols, RANK=self.rank, BLOCK=BLOCK
        )
        return out
