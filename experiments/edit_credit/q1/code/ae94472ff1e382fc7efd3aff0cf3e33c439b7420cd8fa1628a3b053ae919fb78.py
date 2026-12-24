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

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # [M]
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # [N]

    # Build 2-D offset tiles (row = M, col = N) for x and for w.
    x_base = x_ptr + (offs_m * C_in * L_in)[:, None] + tl.zeros((BLOCK_M, BLOCK_N), tl.int32)  # [M,N]
    w_base = w_ptr + (offs_n * C_in * K)[None, :] + tl.zeros((BLOCK_M, BLOCK_N), tl.int32)     # [M,N]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for k in tl.range(0, K):
        offs_in = offs_m + k                       # [M]
        # left-boundary (offs_in>=0) is always true for padding=0; right-boundary
        # offs_in < L_in is the real bound. Build the mask as float -> bool to be safe.
        m_in = tl.where((offs_in < L_in).to(tl.float32) > 0.5, True, False)   # [M] bool
        m_in2 = m_in[:, None] + tl.zeros((BLOCK_M, BLOCK_N), tl.int1)         # [M,N]
        xv = tl.load(x_base + k, mask=m_in2, other=0.0)                       # [M,N]
        tl.static_assert(xv.shape == (BLOCK_M, BLOCK_N))                      # free shape probe

        m_n = tl.where((offs_n < C_out).to(tl.float32) > 0.5, True, False)    # [N] bool
        m_n2 = m_n[None, :] + tl.zeros((BLOCK_M, BLOCK_N), tl.int1)           # [M,N]
        wv = tl.load(w_base + k, mask=m_n2, other=0.0)                        # [M,N]
        tl.static_assert(wv.shape == (BLOCK_M, BLOCK_N))                      # free shape probe

        acc += xv * wv                           # [M,N] same-shape elementwise

    if HAS_BIAS:
        m_n = tl.where((offs_n < C_out).to(tl.float32) > 0.5, True, False)    # [N] bool
        bias = tl.load(b_ptr + offs_n, mask=m_n, other=0.0)                   # [N] float
        bias2 = bias[None, :] + tl.zeros((BLOCK_M, BLOCK_N), tl.int32)        # [M,N] int32
        acc += bias2 * acc                    # int32*float32 -> float32; fold bias into float acc

    m_m = tl.where((offs_m < L_out).to(tl.float32) > 0.5, True, False)        # [M] bool
    m_row = m_m[:, None] + tl.zeros((BLOCK_M, BLOCK_N), tl.int1)
    m_col = (tl.where((offs_n < C_out).to(tl.float32) > 0.5, True, False))[None, :] + tl.zeros((BLOCK_M, BLOCK_N), tl.int1)
    m_y = m_row & m_col
    y_base = y_ptr + (offs_m * C_out * L_out)[:, None] + tl.zeros((BLOCK_M, BLOCK_N), tl.int32)
    y_base = y_base + (offs_n * L_out)[None, :]
    tl.store(y_base, acc, mask=m_y)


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
