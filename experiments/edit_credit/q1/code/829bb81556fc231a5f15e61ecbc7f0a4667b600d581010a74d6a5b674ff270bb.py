import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    X, Out,
    N, M,
    BLK_N: tl.constexpr,
    BLK_M: tl.constexpr,
):
    # X: [N, M, D]  (num_dims = D, summed over)
    # Out: [N, M]
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    n = pid_n
    m = pid_m

    # Sum over D dimension: X[n, m, :]
    d_off = tl.arange(0, BLK_M)
    x = tl.load(X + (n * M + m) * M + d_off, mask=d_off < M, other=0.0)
    s = tl.sum(x, axis=0)

    # Softmax over last dim (M) for row n: need full row of summed values
    m_off = tl.arange(0, BLK_N)
    row_mask = m_off < M
    # sum over D for each m in row
    row = tl.load(X + (n * M + m_off) * M + d_off,
                  mask=row_mask[:, None] & (d_off < M)[None, :], other=0.0)
    row_sum = tl.sum(row, axis=1)  # [BLK_N]

    max_val = tl.max(row_sum, axis=0)
    exp = tl.exp(row_sum - max_val)
    exp = tl.where(row_mask, exp, 0.0)
    denom = tl.sum(exp, axis=0)
    softmax = exp / denom

    # tril: keep where m_off <= m
    result = tl.where(m_off <= m, softmax, 0.0)
    tl.store(Out + n * M + m_off, result, mask=row_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        N, M, D = x.shape
        out = torch.empty((N, M), dtype=x.dtype, device=x.device)
        BLK_M = triton.next_power_of_2(M)
        BLK_N = triton.next_power_of_2(M)
        grid = (N, M)
        _sum_softmax_tril_kernel[grid](
            x, out, N, M,
            BLK_N=BLK_N, BLK_M=BLK_M,
        )
        return out
