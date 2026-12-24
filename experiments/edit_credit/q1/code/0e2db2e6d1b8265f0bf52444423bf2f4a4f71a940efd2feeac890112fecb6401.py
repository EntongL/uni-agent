import torch
import triton
import triton.language as tl


@triton.jit
def _sub_polar_kernel(a_ptr, b_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    # a and b have shape [32, 2, 8, 8]; N = 32*8*8 = 2048 (batch, rest) pairs
    e = offs
    batch = e // 64
    rest = e % 64
    # base index for (batch, rest) at channel 0
    base = batch * 128 + rest
    a0 = tl.load(a_ptr + base, mask=mask, other=0.0)
    b0 = tl.load(b_ptr + base, mask=mask, other=0.0)
    a1 = tl.load(a_ptr + base + 64, mask=mask, other=0.0)
    b1 = tl.load(b_ptr + base + 64, mask=mask, other=0.0)
    x = a0 - b0
    y = a1 - b1
    r = tl.sqrt(x * x + y * y)
    # atan2(y, x) via 2*arctan(y / (r + x)); handle r+x==0 (x<0,y==0) -> pi
    denom = r + x
    # where denom == 0, result should be pi (y==0, x<0)
    safe_denom = tl.where(denom == 0, 1.0, denom)
    theta = 2.0 * tl.arctan(y / safe_denom)
    theta = tl.where(denom == 0, 3.141592653589793, theta)
    tl.store(out_ptr + base, r, mask=mask)
    tl.store(out_ptr + base + 64, theta, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(a)
        N = a.shape[0] * a.shape[2] * a.shape[3]  # 32*8*8 = 2048
        BLOCK = 256
        grid = (N // BLOCK,)
        _sub_polar_kernel[grid](a, b, out, N, BLOCK=BLOCK)
        return out
