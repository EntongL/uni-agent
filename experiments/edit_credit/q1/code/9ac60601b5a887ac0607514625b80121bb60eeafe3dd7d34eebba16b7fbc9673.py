import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    X, Out,
    N, M, D,
    BLK_M: tl.constexpr,
    BLK_D: tl.constexpr,
):
    # X: [N, M, D]  (sum over D)
    # Out: [N, M]
    # One program per row n: compute full row, apply tril, store whole row.
    n = tl.program_id(0)

    m_off = tl.arange(0, BLK_M)
    d_off = tl.arange(0, BLK_D)
    mask = (m_off < M)[:, None] & (d_off < D)[None, :]
    base = X + (n * M) * D
    tile = tl.load(base + m_off[:, None] * D + d_off[None, :],
                   mask=mask, other=0.0)
    row_sum = tl.sum(tile, axis=1)  # [BLK_M]

    max_val = tl.max(row_sum, axis=0)
    exp = tl.exp(row_sum - max_val)
    exp = tl.where(m_off < M, exp, 0.0)
    denom = tl.sum(exp, axis=0)
    softmax = exp / denom

    # tril: keep where col <= row index. For a single row, tril keeps all
    # (row index == n is the row, but tril is over the 2D [N,M] matrix).
    # tril(x) zeros out elements where row < col, i.e. n < m.
    result = tl.where(n >= m_off, softmax, 0.0)
    tl.store(Out + n * M + m_off, result, mask=m_off < M)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        N, M, D = x.shape
        out = torch.empty((N, M), dtype=x.dtype, device=x.device)
        BLK_M = triton.next_power_of_2(M)
        BLK_D = triton.next_power_of_2(D)
        grid = (N,)
        _sum_softmax_tril_kernel[grid](
            x, out, N, M, D,
            BLK_M=BLK_M, BLK_D=BLK_D,
        )
        return out
