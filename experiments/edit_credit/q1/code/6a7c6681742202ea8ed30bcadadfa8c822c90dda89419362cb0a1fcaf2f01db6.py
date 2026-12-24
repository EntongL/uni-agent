import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
#  transpose(x, 1, transpose_dim)  ->  Conv1d  ->  Conv1d   (all in Triton)
#
#  Reference:
#     x = transpose(x, 1, transpose_dim)   # [N, Ci, L]
#     y = conv1(x)  Conv1d(Ci->Co, k, s, p)  # [N, Co, L2]
#     z = conv2(y)  Conv1d(Co->Co, k, s, p)  # [N, Co, L3]
#
#  Implemented as three generic Triton kernels:
#     _transpose_kernel : the leading channel/width swap (identity when dim==1)
#     _conv1d_kernel    : im2col GEMM conv, used twice (conv1 then conv2)
#  Weights/biases are plain nn.Parameters (no nn.Conv1d module, no matmul).
# ---------------------------------------------------------------------------


@triton.jit
def _transpose_kernel(
    x_ptr,        # in : [N, Ci, W, H]
    y_ptr,        # out: [N, W, Ci, H]
    N, Ci, W, H,
    BC: tl.constexpr, BW: tl.constexpr, BH: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_h = tl.program_id(2)
    n = tl.program_id(3)

    ci = pid_c * BC + tl.arange(0, BC)
    w = pid_w * BW + tl.arange(0, BW)
    h = pid_h * BH + tl.arange(0, BH)

    mask = (ci[:, None, None] < Ci) & (w[None, :, None] < W) & (h[None, None, :] < H)

    v = tl.load(x_ptr + n * Ci * W * H + ci[:, None, None] * (W * H)
                + w[None, :, None] * H + h[None, None, :], mask=mask, other=0.0)
    tl.store(y_ptr + n * W * Ci * H + w[:, None, None] * (Ci * H)
             + ci[None, :, None] * H + h[None, None, :], tl.trans(v, (1, 0, 2)), mask=mask)


@triton.jit
def _conv1d_kernel(
    x_ptr,        # in : [N, Cin, L]  contiguous
    w_ptr,        # weight : [Cout, Cin, K] contiguous (o, i, k)
    b_ptr,        # bias : [Cout]
    out_ptr,      # out: [N, Cout, Lout]
    N, Cin, L, K, stride_x, Lout,
    BM: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // Lout
    w2 = pid % Lout

    o = tl.arange(0, BM)
    i = tl.arange(0, BK)

    base = n * Cin * L
    acc = tl.zeros((BM, 1), dtype=x_ptr.dtype.element_ty)
    for k in tl.static_range(K):
        pos = (w2 * stride_x) - (K - 1 - k)
        i_pos = i + pos
        ok = (i_pos >= 0) & (i_pos < L)
        xv = tl.load(x_ptr + base + i_pos * Cin + i, mask=ok, other=0.0)  # [BK]
        wv = tl.load(w_ptr + o[:, None] * (Cin * K) + i[None, :] * K + k)  # [BM, BK]
        acc = tl.dot(wv, xv[:, None], acc, out_dtype=x_ptr.dtype.element_ty)
    bv = tl.load(b_ptr + o)
    acc += bv[:, None]
    op = out_ptr + n * Lout * BM + w2 * BM + o
    tl.store(op, acc[:, 0])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.transpose_dim = transpose_dim
        self.conv1_w = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size))
        self.conv1_b = nn.Parameter(torch.empty(out_channels))
        self.conv2_w = nn.Parameter(torch.empty(out_channels, out_channels, kernel_size))
        self.conv2_b = nn.Parameter(torch.empty(out_channels))

    def forward(self, x):
        x = x.contiguous()
        N, Ci, W, H = x.shape
        Co = self.out_channels
        K = self.kernel_size
        sx = self.stride
        p = self.padding
        d = self.transpose_dim

        if d == 1:
            in_t = x
            L = W
        else:
            in_t = torch.empty((N, W, Ci, H), device=x.device, dtype=x.dtype)
            BC = 8
            BW = 8
            BH = triton.next_power_of_2(H)
            if BH < 1:
                BH = 1
            grid_t = (triton.cdiv(Ci, BC), triton.cdiv(W, BW), triton.cdiv(H, BH), N)
            _transpose_kernel[grid_t](x, in_t, N, Ci, W, H, BC=BC, BW=BW, BH=BH)
            L = W

        Wout = (L + 2 * p - K) // sx + 1
        y = torch.empty((N, Co, Wout), device=x.device, dtype=x.dtype)
        z = torch.empty((N, Co, Wout), device=x.device, dtype=x.dtype)

        BM1 = triton.next_power_of_2(Co)
        BK1 = triton.next_power_of_2(Ci)
        if BM1 < 16:
            BM1 = 16
        if BK1 < 16:
            BK1 = 16
        BM2 = triton.next_power_of_2(Co)
        BK2 = triton.next_power_of_2(Co)
        if BM2 < 16:
            BM2 = 16
        if BK2 < 16:
            BK2 = 16

        grid = (N * Wout,)
        _conv1d_kernel[grid](in_t, self.conv1_w, self.conv1_b, y, N, Ci, L, K, sx, Wout, BM=BM1, BK=BK1)
        _conv1d_kernel[grid](y, self.conv2_w, self.conv2_b, z, N, Co, Wout, K, sx, Wout, BM=BM2, BK=BK2)

        return z
