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

    # contiguous row-major over (N, M, K): n stride M*K, m stride K, k stride 1
    k = offs % K
    t = offs // K
    m = t % M
    n = t // M

    # torch.roll: out[n][m] = x[(n - dN) % N][(m - dM) % M]
    sn = (n - dN) % N
    sm = (m - dM) % M

    x = tl.load(X + sn * (M * K) + sm * K + k, mask=mask, other=0.0)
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
        N = shape[1]
        M = shape[2]
        K = shape[3]
        dN = shift_amount[0] % N
        dM = shift_amount[1] % M
        total = x.numel()
        BLOCK_SIZE = _next_pow2(max(1, min(1024, total)))
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll_sin_kernel[grid](x, out, N, M, K, dN, dM, BLOCK_SIZE)
        return out
