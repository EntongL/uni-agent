import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    C, M, W, K, P,
    sx0, sx1, sx2,
    sy0, sy1, sy2,
    BK: tl.constexpr,
    KC: tl.constexpr,
):
    m = tl.program_id(0)
    pid_w = tl.program_id(1)
    b = tl.program_id(2)

    m_off = tl.arange(0, 1)
    w_offs = pid_w * BK + tl.arange(0, BK)
    w_mask = w_offs < W
    wbase = tl.where(w_mask, w_offs, 0)

    m_mask = m_off < M
    m_mask_2 = m_mask[:, None]
    w_mask_2 = w_mask[None, :]

    acc = tl.zeros((1, BK), dtype=tl.float32)
    for c in tl.range(0, C):
        for k in tl.range(0, K):
            # wt[m, w] = w[m, c, k] broadcast over the width tile
            wt = tl.load(w_ptr + m_off[:, None] * KC + c * K + k,
                         mask=m_mask_2, other=0.0)  # [1, 1]
            # xb[m, w] = x[b, c, w - P - k]
            base = wbase - P - k
            mbase = (base >= 0) & (base < W) & w_mask_2
            xb = tl.load(x_ptr + b * sx0 + c * sx1 + base[None, :],
                         mask=mbase, other=0.0)  # [1, BK]
            acc += wt * xb  # [1, BK]

    bias = tl.load(b_ptr + m_off, mask=m_mask, other=0.0)  # [1]
    y = (acc + bias[:, None]).to(y_ptr.dtype.element_ty)  # [1, BK]

    ybase = y_ptr + b * sy0 + m * sy1
    tl.store(ybase + w_offs[None, :] * sy2, y, mask=w_mask_2)


def _conv1d(x, conv, C, M, W, K, P):
    B = x.shape[0]
    w = conv.weight.contiguous()
    bb = conv.bias.contiguous()
    xc = x.contiguous()
    sx0, sx1, sx2 = xc.stride()
    y = torch.empty((B, M, W), dtype=x.dtype, device=x.device)
    sy0, sy1, sy2 = y.stride()
    BK = 32
    nw = (W + BK - 1) // BK
    grid = (M, nw, B)
    _conv1d_kernel[grid](
        xc, w, bb, y, C, M, W, K, P, sx0, sx1, sx2, sy0, sy1, sy2,
        BK=BK, KC=C * K,
    )
    return y


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        x = torch.transpose(x, 1, self.transpose_dim)
        B, C, W = x.shape
        x = x.contiguous()
        c1 = self.transpose
        c2 = self.conv1d
        x1 = _conv1d(x, c1, C, c1.out_channels, W, c1.kernel_size[0], c1.padding[0])
        x2 = _conv1d(x1, c2, c1.out_channels, c2.out_channels, W, c2.kernel_size[0], c2.padding[0])
        return x2
