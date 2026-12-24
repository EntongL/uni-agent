import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumprod_dim0_tile(X, Y, M, N,
                       BM: tl.constexpr, BN: tl.constexpr):
    # Inclusive prefix product along dim 0, 2D-tiled.
    # pid_m tiles the sequential leading dim in row-blocks of BM.
    # pid_n tiles the independent trailing dim in col-blocks of BN.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m0 = pid_m * BM
    offs_n = pid_n * BN + tl.arange(0, BN)
    nmask = offs_n < N

    # ---- block-level carry: product of all rows above this row-block ----
    carry = tl.full((BN,), 1.0, dtype=X.dtype.element_ty)
    for base in tl.range(0, m0, BM):
        for kk in tl.range(0, BM, 1):
            rr = base + kk
            valid = (rr < M) & nmask
            v = tl.load(X + rr * N + offs_n, mask=valid)
            carry = carry * v

    # ---- intra-block inclusive scan over the BM rows of this block ----
    run = carry
    for kk in tl.range(0, BM, 1):
        rr = m0 + kk
        valid = (rr < M) & nmask
        v = tl.load(X + rr * N + offs_n, mask=valid)
        run = run * v
        tl.store(Y + rr * N + offs_n, run, mask=valid)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 1:
            x2 = x.view(-1, 1)
            was1d = True
        else:
            x2 = x
            was1d = False
        M = int(x2.shape[0])
        N = int(x2.shape[1])

        BM = 8
        BN = 16
        if BN > N:
            BN = max(1, triton.next_power_of_2(N))
        if BM > M:
            BM = max(1, triton.next_power_of_2(M))

        y = torch.empty_like(x2)
        grid = ((M + BM - 1) // BM, (N + BN - 1) // BN)
        _cumprod_dim0_tile[grid](x2, y, M, N, BM=BM, BN=BN)

        if was1d:
            return y.view(-1)
        return y


def get_inputs():
    return [torch.randn(10, 5)]


def get_init_inputs():
    return []
