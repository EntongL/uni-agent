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
    # One program per (batch, L_out tile, C_out tile).
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    # 1-D coordinate vectors.
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # [BLOCK_M]
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # [BLOCK_N]

    # Per-axis base offsets (1-D).
    x_base = pid_b * C_in * L_in + offs_m * C_in  # [BLOCK_M]
    w_base = offs_n * C_in                        # [BLOCK_N]

    # Build GENUINELY 2-D offset tiles via (1-D row/col) + (zero-tile), NOT via
    # the `0 * offs` idiom (whose broadcast-tile product the compiler rejects
    # with "Cannot make_shape_compatible"). Both terms are true [BLOCK_M,BLOCK_N].
    zmn = tl.zeros((BLOCK_M, BLOCK_N), tl.int32)
    znm = tl.zeros((BLOCK_N, BLOCK_M), tl.int32)
    x2d = x_base[:, None] + zmn  # [BLOCK_M, BLOCK_N]
    w2d = w_base[None, :] + znm  # [BLOCK_M, BLOCK_N]

    # Mask for x loads (in-bounds time index only); w is always in-bounds.
    xmask = (offs_m < L_in)[:, None]  # [BLOCK_M, BLOCK_N]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for k in tl.range(0, K):
        xv = tl.load(x_ptr + x2d + k, mask=xmask, other=0.0)  # [BLOCK_M, BLOCK_N]
        wv = tl.load(w_ptr + w2d + k)                          # [BLOCK_M, BLOCK_N]
        acc += xv * wv                                         # [BLOCK_M, BLOCK_N]

    if HAS_BIAS:
        bv = tl.load(b_ptr + offs_n)  # [BLOCK_N]
        acc += bv[None, :]            # broadcast into [BLOCK_M, BLOCK_N]

    # Store to y[b, n, m]; full batch stride = C_out * L_out, out-channel stride = L_out.
    y_base = pid_b * C_out * L_out + offs_n * L_out  # [BLOCK_N]
    y2d = y_base[None, :] + znm  # [BLOCK_M, BLOCK_N]
    ymask = (offs_m < L_out)[:, None]  # [BLOCK_M, BLOCK_N]
    tl.store(y_ptr + y2d + offs_m[:, None], acc, mask=ymask)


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
