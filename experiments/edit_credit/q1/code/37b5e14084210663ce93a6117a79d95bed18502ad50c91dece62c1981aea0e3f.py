import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_partial_kernel(Xp, Yp, Outp,
                            M, N, K,
                            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    b = tl.program_id(0)

    offs_i = tl.arange(0, BM)
    offs_j = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    valid_i = offs_i < M
    valid_j = offs_j < N
    valid_ij = valid_i[:, None] & valid_j[None, :]

    x_base = Xp + b * M * K
    y_base = Yp + b * K * N

    # bmm partial for this batch, masked to valid (i,j) so OOB tile slots are 0.
    # summing over all valid (i,j) equals sum of C_b (sum over all valid k for small K).
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k0i = k0 + offs_k
        valid_k = k0i < K
        xb = x_base + offs_i[:, None] * K + k0i[None, :]
        yb = y_base + k0i[:, None] * N + offs_j[None, :]
        xv = tl.load(xb, mask=(valid_i[:, None] & valid_k[None, :]), other=0.0)
        yv = tl.load(yb, mask=(valid_k[:, None] & valid_j[None, :]), other=0.0)
        acc += tl.dot(xv, yv)

    acc = acc * valid_ij.to(acc.dtype)
    tl.store(Outp + b, tl.sum(acc))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]

        BM = 64
        BN = 64
        BK = 16

        partials = torch.empty((B,), device=x.device, dtype=torch.float32)
        _bmm_sum_partial_kernel[(B,)](x, y, partials, M, N, K, BM=BM, BN=BN, BK=BK)
        return partials.sum()


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2, 3, 4)
    y = torch.randn(2, 4, 3)
    ref = torch.sum(torch.bmm(x, y))
    m = ModelNew()
    got = m(x, y)
    print("ref", ref.item(), "got", got.item(), "close", torch.allclose(ref, got, atol=1e-3))
