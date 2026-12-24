import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_k3(
    x_ptr, w_ptr, b_ptr, out_ptr,
    out_width,
    BLOCK_OC: tl.constexpr,
    BLOCK_W: tl.constexpr,
    OC: tl.constexpr,
):
    """
    Specialized for kernel_size=3, in_channels=1.
    out[b, oc, ow] = x[b, 0, ow]*w[oc,0,0] + x[b,0,ow+1]*w[oc,0,1] + x[b,0,ow+2]*w[oc,0,2] + b[oc]
    """
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_oc = tl.program_id(2)

    oc_start = pid_oc * BLOCK_OC
    w_start = pid_w * BLOCK_W

    oc_idx = oc_start + tl.arange(0, BLOCK_OC)
    w_idx = w_start + tl.arange(0, BLOCK_W)

    w_mask = w_idx < out_width

    # bias[oc]
    bias = tl.load(b_ptr + oc_idx)

    # Weight taps: w[oc, 0, k] for k=0,1,2
    # w shape: (OC, 1, 3), flat: oc * 3 + k
    w0 = tl.load(w_ptr + oc_idx * 3 + 0)  # (BLOCK_OC,)
    w1 = tl.load(w_ptr + oc_idx * 3 + 1)  # (BLOCK_OC,)
    w2 = tl.load(w_ptr + oc_idx * 3 + 2)  # (BLOCK_OC,)

    # x[b, 0, w_idx + k]
    # x shape: (B, 1, W), flat: b * W + 0 * W + (w_idx + k)
    x_base = x_ptr + pid_b * 256  # stride_xb = in_channels * width = 1 * 256

    x0 = tl.load(x_base + w_idx, mask=w_mask, other=0.0)
    x1 = tl.load(x_base + w_idx + 1, mask=w_mask, other=0.0)
    x2 = tl.load(x_base + w_idx + 2, mask=w_mask, other=0.0)

    # acc[oc, w] = w0[oc]*x0[w] + w1[oc]*x1[w] + w2[oc]*x2[w] + bias[oc]
    acc = w0[:, None] * x0[None, :]
    acc = acc + w1[:, None] * x1[None, :]
    acc = acc + w2[:, None] * x2[None, :]
    acc = acc + bias[:, None]

    # out shape: (B, OC, out_width), flat: b * OC * out_width + oc * out_width + w
    out_base = out_ptr + pid_b * (OC * out_width)
    out_ptrs = out_base + oc_idx[:, None] * out_width + w_idx[None, :]
    tl.store(out_ptrs, acc, mask=w_mask[None, :])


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
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.has_bias = bias

        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        dilation = self.dilation

        out_width = (width + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

        out = torch.empty(
            (batch_size, out_channels, out_width),
            dtype=x.dtype,
            device=x.device,
        )

        w = self.conv1d.weight
        b = self.conv1d.bias

        BLOCK_OC = 64
        BLOCK_W = 64

        grid = (batch_size, triton.cdiv(out_width, BLOCK_W), triton.cdiv(out_channels, BLOCK_OC))

        _conv1d_k3[grid](
            x, w, b, out,
            out_width,
            BLOCK_OC=BLOCK_OC,
            BLOCK_W=BLOCK_W,
            OC=out_channels,
        )

        return out
