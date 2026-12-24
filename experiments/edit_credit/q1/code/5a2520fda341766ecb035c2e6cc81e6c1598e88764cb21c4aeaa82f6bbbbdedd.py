import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(x_ptr, out_ptr,
                     S, T, M,
                     s1, s2,
                     BLOCK: tl.constexpr):
    # x: (B, S, T, M)  out: (B, S, T, M)
    # torch.roll(x, shifts=(s1, s2), dims=(1, 2)):
    #   out[b, i, j, k] = sin( x[b, (i - s1) mod S, (j - s2) mod T, k] )
    # Fully linear index decomposition: one element per thread.
    total = S * T * M
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    flat = offs
    k = flat % M
    tmp = flat // M
    j = tmp % T
    i = tmp // T
    b = flat // (S * T)

    si = (i - s1) % S
    sj = (j - s2) % T

    src = (((b * S + si) * T + sj) * M) + k
    x = tl.load(x_ptr + src, mask=mask)

    tl.store(out_ptr + offs, tl.sin(x), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        shift_amount = self.shift_amount
        B, S, T, M = x.shape
        s1 = int(shift_amount[0])
        s2 = int(shift_amount[1])

        out = torch.empty_like(x)
        total = S * T * M
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _roll_sin_kernel[grid](x, out, S, T, M, s1, s2, BLOCK=BLOCK)
        return out
