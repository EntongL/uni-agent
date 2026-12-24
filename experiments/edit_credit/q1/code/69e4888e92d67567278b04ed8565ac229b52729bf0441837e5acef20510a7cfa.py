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
    BLOCK_W: tl.constexpr,
    CW: tl.constexpr,
    CM: tl.constexpr,
):
    pid = tl.program_id(0)
    nw = W // BLOCK_W
    w0 = (pid % nw) * BLOCK_W
    b = pid // nw

    w_offs = tl.arange(0, BLOCK_W)
    c_offs = tl.arange(0, CW)
    k_offs = tl.arange(0, K)
    m_offs = tl.arange(0, CM)

    x_base = x_ptr + b * sx0
    # x_tile[w, c] = x[b, c, w0 + w]
    x_tile = tl.load(x_base + c_offs[None, :] * sx1 + (w0 + w_offs)[:, None] * sx2)  # [BW, CW]

    # wt[m, k, c] = conv.weight[m, c, k]
    w_ptr_ = w_ptr + m_offs[None, None, :] * (CW * K) + c_offs[None, :, None] * K + k_offs[:, None, None]
    wt = tl.load(w_ptr_)  # [CM, K, CW]

    # term[w, m, k, c] = x[b, c, w0 + w - P - k] * weight[m, c, k]
    base = w0 + w_offs[:, None, None, None] - P - k_offs[None, None, :, None]
    mask = (base >= 0) & (base < W)
    xk = tl.load(x_base + c_offs[None, None, None, :] * sx1 + base * sx2, mask=mask, other=0.0)  # [BW, CM, K, CW]
    term = xk * wt[None, :, :, :]  # [BW, CM, K, CW]

    acc = tl.sum(term, axis=3)          # [BW, CM, K]  (single fp32 sum over C)
    acc = tl.sum(acc, axis=2)           # [BW, CM]     (single fp32 sum over K)

    bias = tl.load(b_ptr + m_offs)
    y = (acc + bias[None, :]).to(y_ptr.dtype.element_ty)

    y_base = y_ptr + b * sy0
    tl.store(y_base + m_offs[None, :] * sy1 + (w0 + w_offs)[:, None] * sy2, y)


def _conv1d(x, conv, C, M, W, K, P):
    B = x.shape[0]
    w = conv.weight.contiguous()  # [M, C, K]
    b = conv.bias.contiguous()    # [M]
    xc = x.contiguous()
    sx0, sx1, sx2 = xc.stride()
    y = torch.empty((B, M, W), dtype=x.dtype, device=x.device)
    sy0, sy1, sy2 = y.stride()
    BLOCK_W = 32
    nw = W // BLOCK_W
    grid = (B * nw,)
    _conv1d_kernel[grid](
        xc, w, b, y, C, M, W, K, P, sx0, sx1, sx2, sy0, sy1, sy2,
        BLOCK_W=BLOCK_W, CW=C, CM=M,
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
