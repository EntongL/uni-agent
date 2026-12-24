import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(x_ptr, mean_ptr, out_ptr,
                         inner, total,
                         BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    base = x_ptr + row * total
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, inner, BLOCK):
        idx = start + offs
        mask = idx < inner
        val = tl.load(base + idx, mask=mask, other=0.0)
        acc += val
    s = tl.sum(acc, axis=0)
    m = tl.load(mean_ptr)
    res = s / inner + m
    tl.store(out_ptr + row, res)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        # x: (B, C, H, W). flatten -> (B, C*H*W); mean over dim 1 -> (B,)
        B = x.shape[0]
        inner = x.numel() // B
        out = torch.empty((B,), dtype=torch.float32, device=x.device)
        BLOCK = 1024
        grid = (B,)
        _flatten_mean_kernel[grid](x, self.mean, out, inner, inner, BLOCK=BLOCK)
        return out
