import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(Xp, Yp, Outp,
                    M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    b = tl.program_id(0)
    pi = tl.program_id(1)
    pj = tl.program_id(2)

    offs_i = pi * BM + tl.arange(0, BM)
    offs_j = pj * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_base = Xp + b * M * K
    y_base = Yp + b * K * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k0i = k0 + offs_k
        xb = x_base + offs_i[:, None] * K + k0i[None, :]
        yb = y_base + k0i[:, None] * N + offs_j[None, :]
        xv = tl.load(xb, mask=(offs_i[:, None] < M) & (k0i[None, :] < K), other=0.0)
        yv = tl.load(yb, mask=(k0i[:, None] < K) & (offs_j[None, :] < N), other=0.0)
        acc += tl.dot(xv, yv)

    out = tl.sum(acc)
    tl.atomic_add(Outp, out)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.zeros((), device=x.device, dtype=x.dtype)

        BM = 32
        BN = 32
        BK = 32

        grid = (B, triton.cdiv(M, BM), triton.cdiv(N, BN))
        _bmm_sum_kernel[grid](x, y, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2, 3, 4)
    y = torch.randn(2, 4, 3)
    ref = torch.sum(torch.bmm(x, y))
    m = ModelNew()
    got = m(x, y)
    print("ref", ref.item(), "got", got.item(), "close", torch.allclose(ref, got, atol=1e-3))
