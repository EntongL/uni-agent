import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    B, IC, OC, K, W, L,
    stride, padding, dilation, has_bias,
    BLOCK_N: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_w = tl.program_id(1)

    w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    n = tl.arange(0, BLOCK_N)

    wrow = w[None, :]
    ncol = n[:, None]

    bmask = (ncol < B) & (wrow < L)

    x_base = x_ptr + (n * IC)[:, None] * K + w[None, :] * K

    for oc in range(OC):
        acc = tl.zeros((BLOCK_N, BLOCK_W), dtype=x_ptr.dtype.element_ty)
        for i in range(K):
            w_in = wrow * stride + i * dilation - padding
            mask = bmask & (w_in >= 0) & (w_in < W)
            xv = tl.load(x_base + i * IC, mask=mask, other=0.0)
            wi = tl.load(w_ptr + oc * IC + i)
            acc += xv * wi
        if has_bias:
            bv = tl.load(b_ptr + oc)
            acc += bv
        y_addr = y_ptr + (n * OC + oc)[:, None] * L + w[None, :]
        tl.store(y_addr, acc, mask=bmask)


class ModelNew(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias,
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.has_bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, IC, W = x.shape
        OC = self.out_channels
        K = self.kernel_size
        L = (W + 2 * self.padding - self.dilation * (K - 1) - 1) // self.stride + 1

        x = x.contiguous()
        w = self.conv1d.weight.detach()
        b = self.conv1d.bias.detach() if self.has_bias else None

        y = torch.empty((B, OC, L), device=x.device, dtype=x.dtype)

        BLOCK_N = 4
        BLOCK_W = 16

        grid = (triton.cdiv(B, BLOCK_N), triton.cdiv(L, BLOCK_W))
        _conv1d_kernel[grid](
            x, w, b, y,
            B, IC, OC, K, W, L,
            self.stride, self.padding, self.dilation, self.has_bias,
            BLOCK_N=BLOCK_N, BLOCK_W=BLOCK_W,
        )
        return y
