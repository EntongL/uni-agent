import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_2d_kernel(X, Y, M, N, L,
                         BLK_M: tl.constexpr, BLK_N: tl.constexpr):
    """Each program handles one (b, c) 2D matrix of shape (M, N).

    The leading dim index g = b * C + c is recovered arithmetically from the
    flattened program id so we never touch a Python list: torch.tril on a
    tensor whose ndim > 2 keeps dims 0..ndim-3 and masks only the last two
    dims, i.e. the tril pattern repeats for every (b, c) matrix.
    """
    pid = tl.program_id(0)
    r = tl.arange(0, BLK_M)
    c = tl.arange(0, BLK_N)
    C = L // M
    b = pid // C
    cc = pid - b * C
    base = (b * C + cc) * M * N
    offs = base + r[:, None] * N + c[None, :]
    rm = r[:, None] < M
    cm = c[None, :] < N
    valid = rm & cm
    x = tl.load(X + offs, mask=valid, other=0.0)
    x = tl.maximum(x, 0.0)
    keep = (c[None, :] <= r[:, None]) & valid
    tl.store(Y + offs, x, mask=keep)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.dim() >= 2:
            dims = list(x.shape)
            M, N = dims[-2], dims[-1]
            L = int(x.numel() // (M * N))  # number of (b, c) matrices
            BM = _next_pow2(M)
            BN = _next_pow2(N)
            _relu_tril_2d_kernel[(L,)](x, out, M, N, L, BLK_M=BM, BLK_N=BN)
        else:
            N = int(x.numel())
            BN = _next_pow2(N)
            # 1D tensor: torch.tril of a 1-D tensor is identity, ReLU only.
            _relu_tril_2d_kernel[(1,)](x, out, 1, N, 1, BLK_M=1, BLK_N=BN)
        return out


if __name__ == "__main__":
    x = torch.randn(16, 32, 64, 64)
    ref = torch.tril(torch.relu(x))
    got = ModelNew()(x)
    print("shape", tuple(got.shape), "close", torch.allclose(ref, got),
          "maxerr", (ref - got).abs().max().item())
