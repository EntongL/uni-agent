import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sig_ge05_kernel(Xp, Op, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(Xp + offs, mask=mask)
    # sigmoid: 1 / (1 + exp(-x)); -inf -> 0, +inf -> 1, 0 -> 0.5
    e = tl.exp(-x)
    s = 1.0 / (1.0 + e)
    out = (s >= 0.5)
    tl.store(Op + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        x_shape = x.shape
        x_2d = x.reshape(-1, x.shape[-1])
        n = x_2d.numel()
        out = torch.empty_like(x_2d, dtype=torch.bool)
        if n > 0:
            BLOCK_SIZE = 1024
            NUM_PROGS = 256
            per = triton.cdiv(n, NUM_PROGS)
            per = max(1, (per + BLOCK_SIZE - 1) // BLOCK_SIZE * BLOCK_SIZE)
            grid = (triton.cdiv(n, per),)
            _sig_ge05_kernel[grid](x_2d, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x_shape)
