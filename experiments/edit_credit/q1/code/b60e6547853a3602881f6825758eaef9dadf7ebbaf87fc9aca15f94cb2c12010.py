import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    stride_xb, stride_xc, stride_xw,
    stride_woc, stride_wic, stride_wk,
    stride_ob, stride_oci, stride_ow,
    out_width,
    BLOCK_OC: tl.constexpr,
    BLOCK_W: tl.constexpr,
    KSIZE: tl.constexpr,
    IC: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_oc = tl.program_id(2)

    oc_start = pid_oc * BLOCK_OC
    w_start = pid_w * BLOCK_W

    oc_idx = oc_start + tl.arange(0, BLOCK_OC)
    w_idx = w_start + tl.arange(0, BLOCK_W)

    if HAS_BIAS:
        bias = tl.load(b_ptr + oc_idx)
    else:
        bias = tl.zeros((BLOCK_OC,), dtype=x_ptr.dtype.element_ty)

    acc = tl.zeros((BLOCK_OC, BLOCK_W), dtype=x_ptr.dtype.element_ty)

    for k in tl.static_range(KSIZE):
        for ic in tl.static_range(IC):
            x_val = tl.load(x_ptr + pid_b * stride_xb + ic * stride_xc + (w_idx + k) * stride_xw)
            w_val = tl.load(w_ptr + oc_idx * stride_woc + ic * stride_wic + k * stride_wk)
            acc += w_val[:, None] * x_val[None, :]

    acc += bias[:, None]

    out_ptrs = out_ptr + pid_b * stride_ob + oc_idx[:, None] * stride_oci + w_idx[None, :] * stride_ow
    tl.store(out_ptrs, acc)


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

        # Use nn.Conv1d to match state_dict structure with reference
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

        BLOCK_OC = min(64, out_channels)
        BLOCK_W = min(64, out_width)

        grid = (batch_size, triton.cdiv(out_width, BLOCK_W), triton.cdiv(out_channels, BLOCK_OC))

        stride_xb = in_channels * width
        stride_xc = width
        stride_xw = 1

        stride_woc = in_channels * kernel_size
        stride_wic = kernel_size
        stride_wk = 1

        stride_ob = out_channels * out_width
        stride_oci = out_width
        stride_ow = 1

        _conv1d_kernel[grid](
            x, w, b, out,
            stride_xb, stride_xc, stride_xw,
            stride_woc, stride_wic, stride_wk,
            stride_ob, stride_oci, stride_ow,
            out_width,
            BLOCK_OC=BLOCK_OC,
            BLOCK_W=BLOCK_W,
            KSIZE=kernel_size,
            IC=in_channels,
            HAS_BIAS=self.has_bias,
        )

        return out
