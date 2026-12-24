import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_fwd_kernel(
    X, W, B, Y,
    N, C, HW, eps,
    BN: tl.constexpr, BHW: tl.constexpr, NCHUNK: tl.constexpr,
):
    c = tl.program_id(0)
    nb = tl.program_id(1)

    w = tl.load(W + c)
    b = tl.load(B + c)

    offs_n = nb * BN + tl.arange(0, BN)
    m_n = offs_n < N
    base = offs_n * (C * HW) + c * HW

    # accumulate mean/var over HW in NCHUNK chunks of width BHW
    s = tl.zeros((BN,), dtype=X.dtype.element_ty)
    q = tl.zeros((BN,), dtype=X.dtype.element_ty)
    for k in tl.range(0, NCHUNK):
        offs_hw = k * BHW + tl.arange(0, BHW)
        m_hw = offs_hw < HW
        mask = m_n[:, None] & m_hw[None, :]
        x = tl.load(X + base[:, None] + offs_hw[None, :], mask=mask, other=0.0)
        xm = tl.where(mask, x, 0.0)
        s += tl.sum(xm, 1)
        q += tl.sum(xm * xm, 1)

    mean = s / HW
    var = q / HW - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    for k in tl.range(0, NCHUNK):
        offs_hw = k * BHW + tl.arange(0, BHW)
        m_hw = offs_hw < HW
        mask = m_n[:, None] & m_hw[None, :]
        x = tl.load(X + base[:, None] + offs_hw[None, :], mask=mask, other=0.0)
        y = (x - mean[:, None]) * rstd[:, None] * w + b
        tl.store(Y + base[:, None] + offs_hw[None, :], y, mask=mask)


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
        BHW = 512
        NCHUNK = (HW + BHW - 1) // BHW
        BN = 16
        NB = (N + BN - 1) // BN
        grid = (C, NB)
        _gn_fwd_kernel[grid](
            x, self.weight, self.bias, y,
            N, C, HW, eps,
            BN=BN, BHW=BHW, NCHUNK=NCHUNK,
        )
        return y
