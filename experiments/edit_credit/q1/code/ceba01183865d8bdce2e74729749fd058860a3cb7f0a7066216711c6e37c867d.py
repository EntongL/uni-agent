import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(X, Y, N, H, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_SIZE)
    base = X + pid * (2 * H)
    offs_h = tl.arange(0, H)
    a = tl.load(base + offs_h)
    b = tl.load(base + H + offs_h)
    a = tl.minimum(tl.maximum(a, 0.0), 6.0)
    b = tl.minimum(tl.maximum(b, 0.0), 6.0)
    y = a * tl.sigmoid(b)
    out = Y + pid * H + offs_h
    tl.store(out, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 1:
            H = shape[0] // 2
            N = 1
            flat = x.view(1, 2 * H)
        else:
            H = shape[-1] // 2
            N = int(torch.numel(x)) // (2 * H)
            flat = x.view(N, 2 * H)
        y = torch.empty((N, H), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = max(1, triton.next_power_of_2(N))
        _relu6_glu_kernel[(BLOCK_SIZE,)](flat, y, N, H, BLOCK_SIZE=BLOCK_SIZE)
        if x.dim() == 1:
            return y.view(H)
        return y.view(shape[:-1] + (H,))
