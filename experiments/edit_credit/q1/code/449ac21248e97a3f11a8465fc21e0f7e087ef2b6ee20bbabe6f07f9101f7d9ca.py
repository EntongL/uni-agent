import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(x_ptr, mean_ptr, out_ptr,
                         C, S, B,
                         BLOCK_SIZE: tl.constexpr):
    # x is (B, C, H, W) contiguous. Produce one scalar per batch row:
    # the mean over the channel dim (C), averaged over H,W as well (each row
    # contributes C*S*S terms, so this equals mean of the row's C*S*S values).
    pid = tl.program_id(0)
    if pid < B:
        b = pid
        base = b * C * S * S
        acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for off in range(0, C * S * S, BLOCK_SIZE):
            idx = off + tl.arange(0, BLOCK_SIZE)
            val = tl.load(x_ptr + base + idx, mask=idx < C * S * S, other=0.0).to(tl.float32)
            acc += val
        mean_val = tl.sum(acc) / (C * S * S)
        m = tl.load(mean_ptr)
        tl.store(out_ptr + b, mean_val + m)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        _flatten_mean_kernel[(B,)](
            x, self.mean, out,
            C, W, B,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
