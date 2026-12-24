import torch
import triton
import triton.language as tl


# Fused sum(bmm(x, y)).  bmm(x, y)[b, i, j] = sum_k x[b, i, k] * y[b, k, j];
# the total over every (b, i, j) is exactly the same sum accumulated here in
# Triton.  x/y are contiguous row-major, so flat indices are exact.
@triton.jit
def _bmm_sum_kernel(X, Y, OUT,
                    B, M, N,
                    K: tl.constexpr,
                    MB: tl.constexpr, NB: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    xb = X + pid_b.to(tl.int64) * (M * K)
    yb = Y + pid_b.to(tl.int64) * (K * N)

    rm = pid_m * MB + tl.arange(0, MB)
    rn = pid_n * NB + tl.arange(0, NB)

    m_mask = rm < M
    n_mask = rn < N

    acc = tl.zeros((MB, NB), dtype=X.dtype.element_ty)
    for k in tl.range(0, K):
        xcol = tl.load(xb + rm * K + k, mask=m_mask, other=0.0)   # (MB,)
        yrow = tl.load(yb + k * N + rn, mask=n_mask, other=0.0)   # (NB,)
        acc += xcol[:, None] * yrow[None, :]

    val = tl.sum(acc)
    prev = tl.load(OUT)
    tl.store(OUT, prev + val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        K = K2
        out = torch.zeros((), dtype=x.dtype, device=x.device)

        MB = 16
        NB = 16
        grid = (B, triton.cdiv(M, MB), triton.cdiv(N, NB))
        _bmm_sum_kernel[grid](x, y, out, B, M, N, K=K, MB=MB, NB=NB)
        return out

    def get_inputs(self):
        batch_size = 2
        seq_len = 3
        feature_len = 4
        x = torch.randn(batch_size, seq_len, feature_len)
        y = torch.randn(batch_size, feature_len, seq_len)
        return [x, y]
