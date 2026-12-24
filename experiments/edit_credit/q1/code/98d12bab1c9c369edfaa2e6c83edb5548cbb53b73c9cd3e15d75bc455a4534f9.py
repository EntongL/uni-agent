import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_dot(
    x_ptr, w_ptr, b_ptr, out_ptr,
    width, out_width,
    BLOCK_OC: tl.constexpr,
    BLOCK_W: tl.constexpr,
    KSIZE: tl.constexpr,
    OC: tl.constexpr,
    KPAD: tl.constexpr,
):
    """
    Use tl.dot with padded kernel dimension.
    KPAD must be >= 16 for tl.dot.
    """
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_oc = tl.program_id(2)

    oc_start = pid_oc * BLOCK_OC
    w_start = pid_w * BLOCK_W

    oc_idx = oc_start + tl.arange(0, BLOCK_OC)
    w_idx = w_start + tl.arange(0, BLOCK_W)
    k_idx = tl.arange(0, KPAD)

    w_mask = w_idx < out_width
    k_mask = k_idx < KSIZE

    # Build input matrix: (BLOCK_W, KPAD)
    # imat[w, k] = x[b, 0, w_idx[w] + k] if k < KSIZE else 0
    x_ptrs = x_ptr + pid_b * width + (w_idx[:, None] + k_idx[None, :])
    imat = tl.load(x_ptrs, mask=w_mask[:, None] & k_mask[None, :], other=0.0)

    # Build weight matrix: (KPAD, BLOCK_OC)
    # wmat[k, oc] = w[oc, 0, k] if k < KSIZE else 0
    w_ptrs = w_ptr + oc_idx[None, :] * KSIZE + k_idx[:, None]
    wmat = tl.load(w_ptrs, mask=k_mask[:, None], other=0.0)

    # GEMM: (BLOCK_W, KPAD) @ (KPAD, BLOCK_OC) -> (BLOCK_W, BLOCK_OC)
    result = tl.dot(imat, wmat)

    # Add bias
    bias = tl.load(b_ptr + oc_idx)
    result = result + bias[None, :]

    # Transpose to (BLOCK_OC, BLOCK_W)
    result_t = tl.trans(result)

    # Store
    out_ptrs = out_ptr + pid_b * (OC * out_width) + oc_idx[:, None] * out_width + w_idx[None, :]
    tl.store(out_ptrs, result_t, mask=w_mask[None, :])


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
        KPAD = 16  # minimum for tl.dot

        grid = (batch_size, triton.cdiv(out_width, BLOCK_W), triton.cdiv(out_channels, BLOCK_OC))

        _conv1d_dot[grid](
            x, w, b, out,
            width, out_width,
            BLOCK_OC=BLOCK_OC,
            BLOCK_W=BLOCK_W,
            KSIZE=kernel_size,
            OC=out_channels,
            KPAD=KPAD,
        )

        return out
