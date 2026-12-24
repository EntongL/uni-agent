import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(x_ptr, alpha_ptr, out_ptr, C, N, BLOCK_SIZE: tl.constexpr):
    # x layout: (B, C, H, W) with H*W == N. alpha indexed by C, broadcast over (B, H, W).
    # One program handles one contiguous (b, h) block of C*N elements (flattened (c, w)).
    pid = tl.program_id(0)
    base = pid * C * N
    for off in tl.range(0, C * N, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < C * N
        c = idx // N
        w = idx - c * N
        x = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        a = tl.load(alpha_ptr + c, mask=mask, other=0.0)
        y = tl.where(x >= 0, x, a * x)
        tl.store(out_ptr + base + idx, y, mask=mask)


@triton.jit
def _cosine_kernel(y_ptr, out_ptr, C, N, BLOCK_SIZE: tl.constexpr):
    # F.cosine_similarity(y, y) reduces over the last dim (size N) for each (b, c):
    #   out[b,c,n] = 1 / sqrt( mean_w y[b,c,w]^2 )
    # so the value depends only on (b, c). Each program handles one (b, c) channel.
    pid = tl.program_id(0)
    acc = tl.zeros((), dtype=tl.float32)
    for start in tl.range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        y = tl.load(y_ptr + pid * N + offs, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(y * y)
    val = 1.0 / tl.sqrt(acc / N)
    for start in tl.range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        tl.store(out_ptr + pid * N + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, alpha_init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters, init=alpha_init)

    def forward(self, x):
        alpha = self.prelu.weight
        B, C, H, W = x.shape
        N = H * W
        x2 = x.reshape(B, C, N)
        y = torch.empty_like(x2)
        _prelu_kernel[(B * H,)](x2, alpha, y, C, N, BLOCK_SIZE=128)

        out = torch.empty_like(x2)
        _cosine_kernel[(B * C,)](y, out, C, N, BLOCK_SIZE=128)
        return out.reshape(B, C, H, W)
