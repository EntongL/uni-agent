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
    BLOCK_M: tl.constexpr,
    CW: tl.constexpr,
    CM: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_m = tl.program_id(1)

    nw = W // BLOCK_W
    w0 = (pid % nw) * BLOCK_W
    b = pid // nw

    w_offs = tl.arange(0, BLOCK_W)
    c_offs = tl.arange(0, CW)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    x_base = x_ptr + b * sx0
    x_tile = tl.load(x_base + c_offs[None, :] * sx1 + (w0 + w_offs)[:, None] * sx2)  # [BW, CW]
    A = tl.trans(x_tile)                       # [CW, BW]
    A64 = A.to(tl.float64)                     # [CW, BW]

    # weight [K, CW, CM]  (permuted [k, c, m]); per k -> [CW, CM]
    w_ptr_ = w_ptr + c_offs[None, :, None] * CM + m_offs[None, None, :]  # [CW, CM, K]
    w = tl.load(w_ptr_).to(tl.float64)

    acc = tl.zeros((BLOCK_W, BLOCK_M), dtype=tl.float64)
    for k in range(0, K):
        wk = tl.trans(w[:, :, k])              # [CM, CW]
        acc = tl.dot(wk, A64, acc)             # [CM, BW]

    acc = tl.reshape(acc, (BLOCK_W, BLOCK_M))  # canonical [BW, CM]
    bias = tl.load(b_ptr + m_offs).to(tl.float64)
    y = (acc + bias[None, :]).to(y_ptr.dtype.element_ty)

    y_base = y_ptr + b * sy0
    tl.store(y_base + m_offs[None, :] * sy1 + (w0 + w_offs)[:, None] * sy2, y)


def _conv1d(x, conv, C, M, W, K, P):
    B = x.shape[0]
    w = conv.weight.permute(2, 1, 0).contiguous()  # [K, C, M]
    b = conv.bias.contiguous()                     # [M]
    xc = x.contiguous()
    sx0, sx1, sx2 = xc.stride()
    y = torch.empty((B, M, W), dtype=x.dtype, device=x.device)
    sy0, sy1, sy2 = y.stride()
    BLOCK_W = 32
    BLOCK_M = 32
    nw = W // BLOCK_W
    grid = (B * nw, triton.cdiv(M, BLOCK_M))
    _conv1d_kernel[grid](
        xc, w, b, y, C, M, W, K, P, sx0, sx1, sx2, sy0, sy1, sy2,
        BLOCK_W=BLOCK_W, BLOCK_M=BLOCK_M, CW=C, CM=M,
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
