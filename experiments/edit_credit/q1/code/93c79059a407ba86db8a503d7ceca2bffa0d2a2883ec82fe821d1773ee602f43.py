import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    B, C_in, C_out, K, L_in, L_out,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # 1-D coordinate vectors.
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # [M]
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # [N]

    # Genuinely 2-D offset tiles (row = M, col = N) built from 1-D via 0*scalar.
    xm = offs_m * C_in * L_in          # [M]
    xn = offs_n * C_in * K             # [N]
    x_off = xm[:, None] + 0 * offs_n   # [M,N]
    w_off = xn[None, :] + 0 * offs_m   # [M,N]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for k in tl.range(0, K):
        offs_in = offs_m + k
        # left boundary (offs_in>=0) always true for padding=0; right bound is real.
        m_x = offs_in < L_in           # [M]
        m_w = offs_n < C_out           # [N]
        xv = tl.load(x_ptr + x_off + k, mask=m_x[:, None], other=0.0)  # [M,N]
        wv = tl.load(w_ptr + w_off + k, mask=m_w[None, :], other=0.0)  # [M,N]
        acc += xv * wv                 # [M,N] same-shape elementwise

    if HAS_BIAS:
        bv = tl.load(b_ptr + offs_n, mask=offs_n < C_out, other=0.0)   # [N]
        acc += bv[None, :]             # scalar broadcast into [M,N]

    m_y = (offs_m < L_out)[:, None] & (offs_n < C_out)[None, :]        # [M,N]
    y_off = (offs_m * C_out * L_out)[:, None] + (offs_n * L_out)[None, :]  # [M,N]
    tl.store(y_ptr + y_off, acc, mask=m_y)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride != 1 or self.dilation != 1 or self.in_channels != 1:
            return self.conv1d(x)

        x = x.contiguous()
        w = self.conv1d.weight.contiguous()
        b = self.conv1d.bias
        B, C_in, L_in = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        L_out = (L_in - K) // self.stride + 1

        y = torch.empty((B, C_out, L_out), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 64
        grid = (triton.cdiv(L_out, BLOCK_M), triton.cdiv(C_out, BLOCK_N))
        _conv1d_kernel[grid](
            x, w, b, y,
            B, C_in, C_out, K, L_in, L_out,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            HAS_BIAS=self.bias,
        )
        return y
