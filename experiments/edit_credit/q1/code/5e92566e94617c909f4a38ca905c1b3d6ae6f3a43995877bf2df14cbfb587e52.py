import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _acos_clamp_min_kernel(X, Y, MINV, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    a = libdevice.acos(x)
    mv = tl.load(MINV + tl.arange(0, 1)).to(tl.float32)
    mvb = tl.max(mv, 0)
    r = tl.maximum(a, mvb)
    tl.store(Y + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super().__init__()
        self.input_dim = input_dim
        self.min_value = min_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        mv_t = torch.tensor([float(self.min_value)], dtype=x.dtype, device=x.device)
        _acos_clamp_min_kernel[grid](x, out, mv_t, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
