import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(X, Y, cond_ptr, shift0, shift1,
                       M, N, P,
                       BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M * N * P

    i = offs // (N * P)
    rem = offs % (N * P)
    j = rem // P
    k = rem % P

    # destination (i, j, k) reads source (i - shift0, j - shift1, k) mod (M, N, P)
    si = (i - shift0) % M
    sj = (j - shift1) % N
    sk = k
    src = si * (N * P) + sj * P + sk

    cond = tl.load(cond_ptr)
    x = tl.load(X + src, mask=mask, other=0.0)
    y = tl.where(x > cond, x, cond)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        cond = self.condition_tensor
        shift0, shift1 = self.shift
        M, N, P = x.shape
        total = M * N * P
        y = torch.empty_like(x)
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _where_roll_kernel[grid](x, y, cond, shift0, shift1, M, N, P, BLOCK=BLOCK)
        return y
