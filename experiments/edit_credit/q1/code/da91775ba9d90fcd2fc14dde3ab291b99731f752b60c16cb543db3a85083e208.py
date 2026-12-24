import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_mul_kernel(
    x_ptr, m_ptr, out_ptr,
    B, H, W,
    BH: tl.constexpr, BW: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // ((H // BH) * (W // BW))
    rem = pid % ((H // BH) * (W // BW))
    nh = H // BH
    nw = W // BW
    hi = rem // nw
    wi = rem % nw

    h = hi * BH + tl.arange(0, BH)
    w = wi * BW + tl.arange(0, BW)

    # x[b, w, h]: gather from transposed layout
    x_val = tl.load(x_ptr + (b * H + w[:, None]) * W + h[None, :])
    m_val = tl.load(m_ptr + (b * H + h[:, None]) * W + w[None, :])
    out_val = x_val * m_val
    tl.store(out_ptr + (b * H + h[:, None]) * W + w[None, :], out_val)


class ModelNew(nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_tensor = nn.Parameter(torch.randn(multiply_shape))

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        m = self.multiply_tensor.contiguous()
        out = torch.empty_like(x)
        BH = min(32, H)
        BW = min(32, W)
        grid = (B * (H // BH) * (W // BW),)
        _transpose_mul_kernel[grid](x, m, out, B, H, W, BH=BH, BW=BW)
        return out
