import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_scalar_kernel(Xp, Yp, Outp,
                           B, M, N, K,
                           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Sum of all bmm entries: sum_{b,i,j,k} x[b,i,k] * y[b,k,j].
    # Elementwise contraction (no tl.dot) so it is portable to non-SM targets and
    # the operator stays a real Triton kernel.  OOB i/j/k are masked to 0 so padded
    # slots contribute exactly 0; the inner tl.sum over k gives C_b[i,j] for valid
    # (i,j), then tl.sum over the valid (i,j) tile gives the batch total.
    offs_i = tl.arange(0, BM)
    offs_j = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    valid_i = offs_i < M
    valid_j = offs_j < N
    valid_ij = valid_i[:, None] & valid_j[None, :]
    valid_ij_f = valid_ij.to(Xp.dtype.element_ty)

    total = tl.zeros((), dtype=Xp.dtype.element_ty)
    for b in range(0, B):
        x_base = Xp + b * M * K
        y_base = Yp + b * K * N

        c_acc = tl.zeros((BM, BN), dtype=Xp.dtype.element_ty)
        for k0 in range(0, K, BK):
            k0i = k0 + offs_k
            valid_k = k0i < K
            xb = x_base + offs_i[:, None] * K + k0i[None, :]
            yb = y_base + k0i[:, None] * N + offs_j[None, :]
            xv = tl.load(xb, mask=(valid_i[:, None] & valid_k[None, :]), other=0.0)
            yv = tl.load(yb, mask=(valid_k[:, None] & valid_j[None, :]), other=0.0)
            part = tl.sum(xv[:, :, None] * yv[None, :, :], 1)
            c_acc += part * valid_ij_f

        total += tl.sum(c_acc)

    tl.store(Outp, total)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]

        BM = 64
        BN = 64
        BK = 16

        out = torch.empty((1,), device=x.device, dtype=torch.float32)
        _bmm_sum_scalar_kernel[(1,)](x, y, out, B, M, N, K, BM=BM, BN=BN, BK=BK)
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2, 3, 4)
    y = torch.randn(2, 4, 3)
    ref = torch.sum(torch.bmm(x, y))
    m = ModelNew()
    got = m(x, y)
    print("ref", ref.item(), "got", got.item(), "close", torch.allclose(ref, got, atol=1e-3))
