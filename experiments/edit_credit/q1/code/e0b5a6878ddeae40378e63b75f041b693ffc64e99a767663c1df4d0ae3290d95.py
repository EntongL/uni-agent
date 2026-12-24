import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    B, IC, OC, K, W, L,
    stride, padding, dilation, has_bias,
    BLOCK_W: tl.constexpr,
):
    pid_w = tl.program_id(0)
    w0 = pid_w * BLOCK_W
    j = tl.arange(0, BLOCK_W)
    wi = w0 + j
    wvalid = wi < L

    for n in range(B):
        xb = x_ptr + n * IC * K
        for oc in range(OC):
            acc = tl.zeros((BLOCK_W,), dtype=x_ptr.dtype.element_ty)
            for i in range(K):
                win = wi * stride + i * dilation - padding
                mask = wvalid & (win >= 0) & (win < W)
                xv = tl.load(xb + win * IC + i, mask=mask, other=0.0)
                cv = tl.load(w_ptr + oc * IC + i)
                acc += xv * cv
            if has_bias:
                bv = tl.load(b_ptr + oc)
                acc += bv
            tl.store(y_ptr + (n * OC + oc) * L + wi, acc, mask=wvalid)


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

        BLOCK_W = 32

        grid = (triton.cdiv(L, BLOCK_W),)
        _conv1d_kernel[grid](
            x, w, b, y,
            B, IC, OC, K, W, L,
            self.stride, self.padding, self.dilation, self.has_bias,
            BLOCK_W=BLOCK_W,
        )
        return y
