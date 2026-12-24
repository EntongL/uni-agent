import torch
import triton
import triton.language as tl


@triton.jit
def _rowcol_bmm_sum_kernel(X, Y, OUT,
                           B, M, K, N,
                           BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    # Fully separable:
    #   sum_{m,n} (x @ y)[m,n] = sum_k ( sum_m x[m,k] ) * ( sum_n y[k,n] )
    # Each program handles one (b, k-tile) and atomically accumulates its
    # partial contribution into the scalar OUT.
    pid_m = tl.program_id(0)   # m-tile index
    pid_n = tl.program_id(1)   # n-tile index
    pid_b = tl.program_id(2)   # batch index

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    offs_n = pid_n * BN + tl.arange(0, BN)

    # mask along m only; K and N tiles are exact (BK == K, BN == N)
    mask_m = offs_m < M

    xb_base = X + pid_b * (M * K)
    yb_base = Y + pid_b * (K * N)

    # ---- x[m, k] over this m-tile, all k -> per-k column sums (BK,) ----
    x_ptrs = xb_base + offs_m[:, None] * K + offs_k[None, :]
    x_tile = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
    x_colsum = tl.sum(x_tile, 0)   # (BK,)

    # ---- y[k, n] over all k, this n-tile -> per-k row sums (BK,) ----
    y_ptrs = yb_base + offs_k[:, None] * N + offs_n[None, :]
    y_tile = tl.load(y_ptrs)
    y_rowsum = tl.sum(y_tile, 1)   # (BK,)

    # ---- this (b, m-tile, n-tile) contributes sum_k x_colsum[k]*y_rowsum[k] ----
    contrib = tl.sum(x_colsum * y_rowsum)

    tl.atomic_add(OUT, contrib)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        assert K == K2

        x = x.contiguous()
        y = y.contiguous()

        out = torch.zeros((), device=x.device, dtype=torch.float32)

        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = K

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _rowcol_bmm_sum_kernel[grid](
            x, y, out, B, M, K, N, BM=BM, BK=BK, BN=BN
        )

        return out


if __name__ == "__main__":
    x = torch.randn(2, 3, 4)
    y = torch.randn(2, 4, 3)
    ref = torch.sum(torch.bmm(x, y))
    m = ModelNew()
    out = m(x, y)
    print("ref", ref.item(), "new", out.item())
