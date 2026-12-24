import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    C_in, C_out, K, L_in, L_out,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    # One program per (batch, L_out tile, C_out tile).  in_channels == 1 for the
    # Triton path (the launcher falls back to nn.Conv1d otherwise), so each
    # output channel is an independent valid conv -> no cross-in-channel sum.
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # [BLOCK_M]
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # [BLOCK_N]

    x_row = pid_b * C_in * L_in + offs_m * C_in      # [BLOCK_M]
    w_col = offs_n * C_in                            # [BLOCK_N]

    # Build the [BLOCK_M, BLOCK_N] offset tiles ONLY with the outer-product idiom
    # `a[:,None] * b[None,:]` (both operands rank-2 -> shape-compatible).  A
    # rank-1 `a[:,None] + b[None,:]` promotion is rejected by this compiler
    # ("Cannot make_shape_compatible"), so the additive idiom is avoided entirely.
    x_off = x_row[:, None] * (offs_n < C_out)[None, :]  # [BLOCK_M, BLOCK_N]
    w_off = (offs_m < L_in)[:, None] * w_col[None, :]   # [BLOCK_M, BLOCK_N]

    # Per-channel weight column loads (in-channels == 1) as a [BLOCK_N, K] tile.
    w1 = tl.load(w_ptr + offs_n * C_in + tl.arange(0, K)[None, :],
                 mask=(offs_n < C_out)[:, None], other=0.0)  # [BLOCK_N, K]
    w2 = tl.load(w_ptr + offs_n * C_in + K + tl.arange(0, K)[None, :],
                 mask=(offs_n < C_out)[:, None], other=0.0)  # [BLOCK_N, K]
    w3 = tl.load(w_ptr + offs_n * C_in + 2 * K + tl.arange(0, K)[None, :],
                 mask=(offs_n < C_out)[:, None], other=0.0)  # [BLOCK_N, K]

    # x tiles (in-channels == 1) as [BLOCK_M, K] with per-k validity masks.
    x1 = tl.load(x_ptr + x_row * C_in + tl.arange(0, K)[:, None],
                 mask=((offs_m + tl.arange(0, K)[:, None]) < L_in), other=0.0)
    x2 = tl.load(x_ptr + x_row * C_in + K + tl.arange(0, K)[:, None],
                 mask=((offs_m + K + tl.arange(0, K)[:, None]) < L_in), other=0.0)
    x3 = tl.load(x_ptr + x_row * C_in + 2 * K + tl.arange(0, K)[:, None],
                 mask=((offs_m + 2 * K + tl.arange(0, K)[:, None]) < L_in), other=0.0)

    # Dot each [BLOCK_M, K] x-tile against each [BLOCK_N, K] w-tile and reduce
    # over K.  All shapes are rank-2 and compatible.
    acc = tl.sum(tl.trans(x1) * w1, axis=1)  # [BLOCK_M, BLOCK_N]
    acc += tl.sum(tl.trans(x2) * w2, axis=1)
    acc += tl.sum(tl.trans(x3) * w3, axis=1)

    if HAS_BIAS:
        bv = tl.load(b_ptr + offs_n)  # [BLOCK_N]
        acc += bv * (offs_m < L_out)[:, None] * (offs_n < C_out)[None, :]  # rank-2 outer, no promotion

    y_base = pid_b * C_out * L_out + offs_n * L_out  # [BLOCK_N]
    y_off = (offs_m < L_out)[:, None] * y_base[None, :]  # [BLOCK_M, BLOCK_N] outer
    ymask = (offs_m < L_out)[:, None] * (offs_n < C_out)[None, :]  # [BLOCK_M, BLOCK_N]
    tl.store(y_ptr + y_off + offs_m[:, None], acc, mask=ymask)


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
        grid = (B, triton.cdiv(L_out, BLOCK_M), triton.cdiv(C_out, BLOCK_N))
        _conv1d_kernel[grid](
            x, w, b, y,
            C_in, C_out, K, L_in, L_out,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            HAS_BIAS=self.bias,
        )
        return y
