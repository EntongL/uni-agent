import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + pid * N + offs, mask=mask, other=float("-inf"))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    sm = e / s
    y = tl.exp(sm)
    tl.store(Y + pid * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 3:
            B, H, W = shape
            x2 = x.view(B * H, W)
        else:
            B, H = shape
            W = shape[-1]
            x2 = x.view(B * H, W)
        y2 = torch.empty_like(x2)
        N = W
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (x2.shape[0],)
        _softmax_exp_kernel[grid](x2, y2, N, BLOCK_SIZE=BLOCK_SIZE)
        return y2.view(shape)
