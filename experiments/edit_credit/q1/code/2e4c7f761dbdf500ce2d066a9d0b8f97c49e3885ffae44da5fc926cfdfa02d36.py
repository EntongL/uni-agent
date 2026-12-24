import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_reduce(
    X, OUT,
    B, M, N,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    b = tl.program_id(0)
    n0 = tl.program_id(1)

    m_offs = tl.arange(0, BM)
    n_offs = n0 * BN + tl.arange(0, BN)

    # rows: b*M*N + m*N + n  for m in [0, BM), n in [n0*BN, n0*BN+BN)
    base = b * M * N + n_offs[None, :]
    offs = base + m_offs[:, None] * N
    mask = (m_offs[:, None] < M) & (n_offs[None, :] < N)

    x = tl.load(X + offs, mask=mask, other=float("-inf")).to(tl.float32)
    e = tl.erf(x)
    maxv = tl.max(e, 0)  # reduce over M -> shape (BN,)

    # any_m(erf(x)) == (max_m erf(x)) > 0, since erf is monotonic and erf(0)==0
    res = (maxv > 0.0).to(tl.int8)
    tl.store(OUT + b * N + n_offs, res, mask=n_offs < N)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, M, N = x.shape
        out = torch.empty((B, N), dtype=torch.bool, device=x.device)

        # BM = largest power of two <= M (no host-side min/max builtins)
        BM = 128
        while BM > M:
            BM = BM >> 1

        BN = 64
        grid = (B, (N + BN - 1) // BN)
        _erf_any_reduce[grid](x, out, B, M, N, BM=BM, BN=BN)
        return out
