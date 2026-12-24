import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(x_ptr, mean_ptr, out_ptr,
                         B, F, total,
                         BLOCK_SIZE: tl.constexpr):
    # x is (B, C, H, W) contiguous; nn.Flatten() -> (B, F) with F = C*H*W.
    # mean over dim 1 -> (B,). Each row mean is the same scalar for the row.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    b = offs // F
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    base = b * F
    for f in range(0, F):
        val = tl.load(x_ptr + base + f, mask=mask, other=0.0).to(tl.float32)
        acc += val
    mean_val = acc / F
    m = tl.load(mean_ptr)
    res = mean_val + m
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        F = x.numel() // B
        total = B * F
        out = torch.empty((B, F), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _flatten_mean_kernel[grid](
            x, self.mean, out,
            B, F, total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
