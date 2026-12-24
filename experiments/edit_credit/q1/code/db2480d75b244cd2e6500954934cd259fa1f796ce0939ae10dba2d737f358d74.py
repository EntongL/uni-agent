import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(X, Y, cond, shift0, shift1,
                       N, P,
                       BLOCK: tl.constexpr):
    i = tl.program_id(0)
    pid = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N * P

    # destination (i, j, k) reads source (i - shift0, j - shift1, k) mod (M, N, P)
    si = (i - shift0) % tl.num_programs(0)
    src_row = si * (N * P)

    rem = offs % P
    j = (offs - rem) // P
    k = rem
    sj = (j - shift1) % N
    src = src_row + sj * P + k

    x = tl.load(X + src, mask=mask, other=0.0)
    y = tl.where(x > cond, x, cond)
    tl.store(Y + (i * (N * P) + offs), y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        cond = self.condition_tensor
        shift0, shift1 = self.shift
        M, N, P = x.shape
        y = torch.empty_like(x)
        BLOCK = 1024
        grid = (M, triton.cdiv(N * P, BLOCK))
        _where_roll_kernel[grid](x, y, cond, shift0, shift1, N, P, BLOCK=BLOCK)
        return y
