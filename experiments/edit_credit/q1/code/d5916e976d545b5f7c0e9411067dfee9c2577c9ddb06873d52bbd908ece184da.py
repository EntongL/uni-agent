import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(X, Out, N, M, K, shift_n, shift_m,
                     BLOCK: tl.constexpr):
    b = tl.program_id(0)
    n = tl.program_id(1)
    sn = (n - shift_n) % N
    # loop over the M*K plane for this (b, n)
    plane = M * K
    for off in range(0, plane, BLOCK):
        lin = off + tl.arange(0, BLOCK)
        mask = lin < plane
        m = lin // K
        k = lin % K
        sm = (m - shift_m) % M
        src = (b * N + sn) * M * K + sm * K + k
        dst = (b * N + n) * M * K + m * K + k
        val = tl.load(X + src, mask=mask, other=0.0)
        tl.store(Out + dst, tl.sin(val), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        B, N, M, K = x.shape
        shift_n, shift_m = self.shift_amount
        BLOCK = 1024
        grid = (B, N)
        _roll_sin_kernel[grid](
            x, out, N, M, K, shift_n, shift_m,
            BLOCK=BLOCK,
        )
        return out
