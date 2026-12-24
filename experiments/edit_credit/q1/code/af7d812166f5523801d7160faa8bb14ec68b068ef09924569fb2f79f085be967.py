import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(X, Y, N, L, x_ld, y_ld,
                       BM: tl.constexpr, BN: tl.constexpr):
    m0 = tl.program_id(0) * BM
    n0 = tl.program_id(1) * BN
    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    xmask = (rm[:, None] < N) & (rn[None, :] < L)
    xv = tl.load(X + rm[:, None] * x_ld + rn[None, :], mask=xmask, other=0.0)
    rv = tl.maximum(xv, 0.0)
    ymask = (rm[:, None] < N) & (rn[None, :] < L + 4)
    tl.store(Y + rm[:, None] * y_ld + (2 + rn[None, :]), rv, mask=ymask)
    rm1 = m0 + tl.arange(0, BM)
    zm = rm1 < N
    e0 = Y + rm1 * y_ld + 0
    e1 = Y + rm1 * y_ld + 1
    e2 = Y + rm1 * y_ld + L + 2
    e3 = Y + rm1 * y_ld + L + 3
    tl.store(e0, 0.0, mask=zm)
    tl.store(e1, 0.0, mask=zm)
    tl.store(e2, 0.0, mask=zm)
    tl.store(e3, 0.0, mask=zm)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        N = B * C
        x_ld = L
        y_ld = L + 4
        out = torch.empty((B, C, L + 4), device=x.device, dtype=x.dtype)
        BM = 32
        BN = 64
        _relu_pad1d_kernel[(triton.cdiv(N, BM), triton.cdiv(L, BN))](
            x, out, N, L, x_ld, y_ld, BM=BM, BN=BN)
        return out
