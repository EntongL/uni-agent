import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(X, Y,
                     N, M, K,
                     dN, dM,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N * M * K

    k = offs % K
    r = offs // K
    m = r % M
    n = r // M

    sn = (n + dN) % N
    sm = (m + dM) % M

    x = tl.load(X + (sn * M + sm) * K + k, mask=mask, other=0.0)
    y = tl.sin(x)
    tl.store(Y + offs, y, mask=mask)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = tuple(shift_amount)

    def forward(self, x):
        shift_amount = self.shift_amount
        x = x.contiguous()
        shape = x.shape
        out = torch.empty_like(x)
        if x.numel() == 0:
            return out
        ndim = x.dim()
        flat = x.view(-1)
        N = shape[1]
        M = shape[2]
        K = x.numel() // (N * M)
        dN = shift_amount[0] % N
        dM = shift_amount[1] % M
        total = N * M * K
        BLOCK_SIZE = _next_pow2(max(1, min(1024, total)))
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll_sin_kernel[grid](flat, out.view(-1), N, M, K, dN, dM, BLOCK_SIZE)
        return out
