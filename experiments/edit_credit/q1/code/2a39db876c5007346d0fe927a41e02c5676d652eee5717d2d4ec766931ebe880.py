import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(x_ptr, mean_ptr, out_ptr,
                         C, S, total,
                         mean_dim,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # out shape is (B, H, W) for mean_dim=1
    w = offs % S
    hw = offs // S
    h = hw % S
    b = hw // S

    if mean_dim == 1:
        # x layout (B, C, H, W), mean over C
        base = ((b * C) + h * S + w) * S
        acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for c in range(0, C):
            val = tl.load(x_ptr + base + c * S * S, mask=mask, other=0.0).to(tl.float32)
            acc += val
        mean_val = acc / C
    else:
        mean_val = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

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
        B, C, H, W = x.shape
        out = torch.empty((B, H, W), device=x.device, dtype=x.dtype)
        total = B * H * W
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _flatten_mean_kernel[grid](
            x, self.mean, out,
            C, W, total,
            self.mean_dim,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
