import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = x * tl.minimum(tl.maximum(x + 3, 0), 6) / 6
    tl.store(Out + offs, y, mask=mask)


@triton.jit
def _stack_copy_kernel(X, Out, H, W, D, BLOCK: tl.constexpr):
    # X: (batch, H, W) ; Out: (input_dim, batch, input_dim, H, W)
    # out[i, b, j, h, w] = x[b, h, w] for all i, j
    pid = tl.program_id(0)
    # linear index over (batch, H, W)
    n = H * W * D
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    b = offs // (H * W)
    hw = offs % (H * W)
    val = tl.load(X + offs, mask=mask)
    # out index: i * (batch * input_dim * H * W) + b * (input_dim * H * W) + j * (H * W) + hw
    inner = H * W
    mid = D * inner
    for i in tl.range(0, D):
        for j in tl.range(0, D):
            out_off = i * (D * mid) + b * mid + j * inner + hw
            tl.store(Out + out_off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch, H, W = x.shape
        d = self.input_dim
        hs = torch.empty_like(x)
        n = batch * H * W
        BLOCK = 1024
        _hardswish_kernel[(triton.cdiv(n, BLOCK),)](x, hs, n, BLOCK=BLOCK)
        out = torch.empty((d, batch, d, H, W), dtype=x.dtype, device=x.device)
        BLOCK2 = 512
        _stack_copy_kernel[(triton.cdiv(n, BLOCK2),)](x, out, H, W, d, BLOCK=BLOCK2)
        return out
