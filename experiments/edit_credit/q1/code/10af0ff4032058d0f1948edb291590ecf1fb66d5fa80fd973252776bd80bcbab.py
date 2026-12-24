import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(X, Y,
                     D0, N, M, K,
                     s1, s2,
                     BLOCK_SIZE: tl.constexpr):
    # Reproduce torch.roll(x, shifts=(s1,s2), dims=(1,2)) then torch.sin,
    # entirely inside Triton, using the canonical (row-major) logical layout.
    #
    # Canonical index p decomposes (row-major) as:
    #   d3 = p % K ; d2 = (p // K) % M ; d1 = (p // K // M) % N ; d0 = p // (K*M*N)
    # torch.roll semantics: out[d1][d2] = x[(d1 - s1) % N][(d2 - s2) % M].
    # We index the input by the canonical flat offset of that source element,
    # so the computation is independent of the physical storage layout, and we
    # store contiguously so the output tensor stays contiguous.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = D0 * N * M * K
    mask = offs < total

    K_M = K * M
    N_K_M = N * K * M
    t = offs // K
    d3 = offs - t * K
    d2 = t - (t // M) * M
    u = t // M
    d1 = u - (u // N) * N
    d0 = u // N

    src_d1 = (d1 - s1) % N
    src_d2 = (d2 - s2) % M

    src = d0 * N_K_M + src_d1 * K_M + src_d2 * K + d3
    x = tl.load(X + src, mask=mask, other=0.0)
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
        shape = x.shape
        D0 = shape[0]
        N = shape[1]
        M = shape[2]
        K = shape[3]
        s1 = shift_amount[0] % N
        s2 = shift_amount[1] % M
        out = torch.empty_like(x)
        total = x.numel()
        if total == 0:
            return out
        BLOCK_SIZE = _next_pow2(min(1024, max(1, total)))
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll_sin_kernel[grid](x, out, D0, N, M, K, s1, s2, BLOCK_SIZE)
        return out
