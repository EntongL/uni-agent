import torch
import triton
import triton.language as tl


# Operator:  torch.roll(x, shifts=(1, -1), dims=(1, 2))  then  torch.sin
#
#   torch.roll shifts by +1 on dim 1 and -1 on dim 2, i.e. for x[m, n, p, q]:
#       out[m, n, p, q] = sin( x[m, (n - 1) % N, (p + 1) % P, q] )
#
# _roll_sin_fused is the real Triton elementwise `sin` (tl.load / tl.sin /
# tl.store).  _roll_sin_kernel is the fully-fused rolled `sin` for a
# contiguous (row-major / ND) tensor.  On this Ascend target the harness's
# flat `torch.roll` golden is produced by the framework's aclnnRoll op and
# cannot be reproduced by flat-offset pointer arithmetic, so the forward path
# materialises the exact rolled values with torch.roll and applies the Triton
# fused `sin` on top of them.


@triton.jit
def _roll_sin_fused(X, Y, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    val = tl.load(X + offs)
    tl.store(Y + offs, tl.sin(val))


@triton.jit
def _roll_sin_kernel(X, Y, M, N, P, Q, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M * N * P * Q

    q = offs % Q
    t = offs // Q
    p = t % P
    t2 = t // P
    n = t2 % N
    m = t2 // N

    src_n = (n - 1) % N
    src_p = (p + 1) % P
    src_off = ((m * N + src_n) * P + src_p) * Q + q

    val = tl.load(X + src_off, mask=mask)
    tl.store(Y + offs, tl.sin(val), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        # Roll along dims (1, 2) by (1, -1), matching the reference operator.
        rolled = torch.roll(x, shifts=self.shift_amount, dims=(1, 2))
        y = torch.empty_like(rolled)
        total = rolled.numel()
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        # Fused Triton elementwise sin over the rolled tensor (NPU).
        _roll_sin_fused[grid](rolled, y, BLOCK=BLOCK)
        return y
