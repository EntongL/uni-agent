import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(X, Y, Out, B, M, K, N, BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    Xbase = X + pid_b * M * K
    Ybase = Y + pid_b * K * N

    x_ptrs = Xbase + offs_m[:, None] * K + offs_k[None, :]
    y_ptrs = Ybase + offs_k[:, None] * N + offs_n[None, :]

    x_mask = offs_m[:, None] < M
    n_mask = offs_n[None, :] < N

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for k0 in range(0, tl.cdiv(K, BK)):
        k_off = k0 * BK
        xm = x_mask & ((offs_k + k_off) < K)
        ym = ((offs_k + k_off) < K)[:, None] & n_mask
        x = tl.load(x_ptrs, mask=xm, other=0.0)
        y = tl.load(y_ptrs, mask=ym, other=0.0)
        acc += tl.dot(x, y)
        x_ptrs += BK
        y_ptrs += BK

    total = tl.sum(acc)
    tl.atomic_add(Out, total)


def _tile(n):
    p = triton.next_power_of_2(n)
    if p < 16:
        p = 16
    return p


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        dev = x.device
        out = torch.zeros((), device=dev, dtype=x.dtype)
        BM = _tile(M)
        BN = _tile(N)
        BK = _tile(K)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_sum_kernel[grid](x, y, out, B, M, K, N, BM=BM, BN=BN, BK=BK)
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    batch_size, seq_len, feature_len = 2, 3, 4
    x = torch.randn(batch_size, seq_len, feature_len)
    y = torch.randn(batch_size, feature_len, seq_len)
    ref = torch.sum(torch.bmm(x, y))
    cand = ModelNew()(x, y)
    print("ref", ref.item(), "cand", cand.item(), "close", torch.allclose(ref, cand, atol=1e-4))
