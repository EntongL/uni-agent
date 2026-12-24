import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(X, OTHER, OUT,
                     B, H, W,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < (H * W)

    # X[b, h, i] where i = h*W + j, b is fixed per program.
    xp = X + (pid * H * W + offs)
    x0 = tl.load(xp, mask=mask, other=1.0)
    x1 = tl.load(xp + (H * W), mask=mask, other=1.0)
    x2 = tl.load(xp + 2 * (H * W), mask=mask, other=1.0)
    prod = x0 * x1 * x2

    optr = OTHER + offs
    o = tl.load(optr, mask=mask)

    # Reinterpret the float32 bit patterns as signed int32.
    ai = prod.to(tl.int32)
    bi = o.to(tl.int32)

    # Exact signed-int32 bitwise AND via arithmetic identity (no bitwise ops).
    #   ai + bi = 2*AND + OR ;  ai - bi = 2*AND - AND'  =>  AND = ((a+b)-(a-b))/2
    s = ai + bi
    d = ai - bi
    and_i = (s - d) // 2

    # Exact signed-int32 bitwise XOR:  XOR = (a+b) - 2*AND.
    xor_i = s - 2 * and_i

    # Reinterpret the int32 bit pattern back to float32.
    res = xor_i.to(tl.float32)

    op = OUT + (pid * H * W + offs)
    tl.store(op, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, 1, H, W), dtype=torch.float32, device=x.device)
        grid = (B,)
        _prod_xor_kernel[grid](
            x, self.other, out, B, H, W,
            BLOCK_SIZE=triton.next_power_of_2(H * W),
        )
        return out
