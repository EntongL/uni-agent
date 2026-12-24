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
    BM: tl.constexpr,
    BK: tl.constexpr,
    KC: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_w = tl.program_id(1)
    b = tl.program_id(2)

    m_offs = pid_m * BM + tl.arange(0, BM)
    w_offs = pid_w * BK + tl.arange(0, BK)
    c_offs = tl.arange(0, C)
    m_mask = m_offs < M
    w_mask = w_offs < W

    acc = tl.zeros((BM, BK), dtype=tl.float32)
    for k in tl.range(0, K):
        # wt[m, c] = w[m, c, k]  (weight layout [M, C, K])
        wt = tl.load(w_ptr + m_offs[:, None] * KC + c_offs[None, :] * K + k,
                     mask=m_mask[:, None], other=0.0)  # [BM, C]
        # xb[c, w] = x[b, c, w - P - k]
        base = w_offs - P - k
        mbase = (base >= 0) & (base < W) & w_mask[None, :]
        xb = tl.load(x_ptr + b * sx0 + c_offs[None, :] * sx1 + base[None, :],
                     mask=mbase, other=0.0)  # [C, BK]
        # acc[m, w] += sum_c w[m, c, k] * x[b, c, w - P - k]
        acc = tl.dot(wt, xb, acc)  # [BM, BK]

    bias = tl.load(b_ptr + m_offs, mask=m_mask, other=0.0)  # [BM]
    acc += bias[:, None]
    y = acc.to(y_ptr.dtype.element_ty)

    ybase = y_ptr + b * sy0
    tl.store(ybase + m_offs[:, None] * sy1 + w_offs[None, :] * sy2, y,
             mask=m_mask[:, None] & w_mask[None, :])


def _conv1d(x, conv, C, M, W, K, P):
    B = x.shape[0]
    w = conv.weight.contiguous()  # [M, C, K]
    bb = conv.bias.contiguous()   # [M]
    xc = x.contiguous()
    sx0, sx1, sx2 = xc.stride()
    y = torch.empty((B, M, W), dtype=x.dtype, device=x.device)
    sy0, sy1, sy2 = y.stride()
    BM = min(M, 64)
    BK = 32
    nw = (W + BK - 1) // BK
    grid = (triton.cdiv(M, BM), nw, B)
    _conv1d_kernel[grid](
        xc, w, bb, y, C, M, W, K, P, sx0, sx1, sx2, sy0, sy1, sy2,
        BM=BM, BK=BK, KC=C * K,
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
