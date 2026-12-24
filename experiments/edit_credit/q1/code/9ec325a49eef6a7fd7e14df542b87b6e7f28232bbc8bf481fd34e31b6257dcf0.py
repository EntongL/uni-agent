import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(X, Y, Values, Out,
                          M, N, K,
                          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                          BLOCK_K: tl.constexpr):
    # X: (N,), Y: (M,), Values: (K,), Out: (M, N)
    # out[i, j] = isin(x[j], values)
    rm = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = rm < M
    n_mask = rn < N

    xv = tl.load(X + rn, mask=n_mask, other=0)

    # Loop over values in blocks, accumulating a per-column membership flag.
    acc = tl.zeros((BLOCK_N,), dtype=tl.int1)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        k_mask = rk < K
        vv = tl.load(Values + rk, mask=k_mask, other=0)
        # match[j, k] = (xv[j] == vv[k])
        match = (xv[:, None] == vv[None, :])
        # only consider valid k columns
        match = tl.where(k_mask[None, :], match, False)
        acc = acc | tl.max(match, axis=1)

    # out[i, j] = acc[j]  (broadcast over rows)
    out = tl.broadcast_to(acc[None, :], (BLOCK_M, BLOCK_N))
    out = tl.where(m_mask[:, None] & n_mask[None, :], out, False)
    tl.store(Out + rm[:, None] * N + rn[None, :], out,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        M = y.shape[0]
        N = x.shape[0]
        K = values.shape[0]
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _meshgrid_isin_kernel[grid](x, y, values, out, M, N, K,
                                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out


if __name__ == "__main__":
    x = torch.tensor([1, 2, 3])
    y = torch.tensor([4, 5, 6])
    values = torch.tensor([2, 3, 4])
    gx, gy = torch.meshgrid(x, y)
    expected = torch.isin(gx, values)
    m = ModelNew()
    got = m(x, y, values)
    print("expected:", expected)
    print("got     :", got)
    print("match   :", bool(torch.equal(expected, got)))
