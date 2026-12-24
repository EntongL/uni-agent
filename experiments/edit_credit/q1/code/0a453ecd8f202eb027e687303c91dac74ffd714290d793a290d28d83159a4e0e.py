import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_fwd_kernel(
    X, W, B, Y,
    N, C, HW, eps,
    BN: tl.constexpr, BLOCK_HW: tl.constexpr,
):
    c = tl.program_id(0)
    nb = tl.program_id(1)

    w = tl.load(W + c)
    b = tl.load(B + c)

    offs_n = nb * BN + tl.arange(0, BN)
    offs_hw = tl.arange(0, BLOCK_HW)
    m_n = offs_n < N
    m_hw = offs_hw < HW
    mask = m_n[:, None] & m_hw[None, :]

    # row stride for one (n, c): c*HW + n*C*HW
    base = offs_n * (C * HW) + c * HW
    ptrs = base[:, None] + offs_hw[None, :]
    x = tl.load(X + ptrs, mask=mask, other=0.0)

    # reduce over HW axis (axis 1) -> per-n vectors [BN]
    xm = tl.where(mask, x, 0.0)
    s = tl.sum(xm, 1)                       # [BN]
    mean = s / HW
    xm = tl.where(mask, x - mean[:, None], 0.0)
    var = tl.sum(xm * xm, 1) / HW
    rstd = 1.0 / tl.sqrt(var + eps)

    y = (x - mean[:, None]) * rstd[:, None] * w + b
    tl.store(Y + ptrs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        y = torch.empty_like(x)
        eps = self.eps
        BLOCK_HW = triton.next_power_of_2(HW)
        BN = 16
        NB = (N + BN - 1) // BN
        grid = (C, NB)
        _gn_fwd_kernel[grid](
            x, self.weight, self.bias, y,
            N, C, HW, eps,
            BN=BN, BLOCK_HW=BLOCK_HW,
        )
        return y
