import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C_out, W, W_out,
    stride, padding, dilation,
    C_in: tl.constexpr,
    K: tl.constexpr,
    BLOCK_OC: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_t = tl.program_id(2)

    oc_start = pid_oc * BLOCK_OC
    t_start = pid_t * BLOCK_T

    oc_idx = oc_start + tl.arange(0, BLOCK_OC)
    t_idx = t_start + tl.arange(0, BLOCK_T)

    # Load bias: (BLOCK_OC,)
    bias = tl.load(b_ptr + oc_idx)

    # acc[oc, t] = sum over ic, k of x[b, ic, t*stride - padding + k*dilation] * w[oc, ic, k]
    acc = tl.zeros((BLOCK_OC, BLOCK_T), dtype=x_ptr.dtype.element_ty)

    for ic in tl.static_range(C_in):
        for k in tl.static_range(K):
            pos = t_idx * stride - padding + k * dilation
            # pos shape: (BLOCK_T,)
            x_vals = tl.load(x_ptr + pid_b * C_in * W + ic * W + pos)
            # x_vals shape: (BLOCK_T,)
            # w[oc, ic, k]: shape (BLOCK_OC,)
            w_vals = tl.load(w_ptr + oc_idx * C_in * K + ic * K + k)
            # outer product: (BLOCK_OC, BLOCK_T)
            acc += w_vals[:, None] * x_vals[None, :]

    # Add bias
    acc += bias[:, None]

    # Store output
    out_pos = t_idx
    out_ptrs = out_ptr + pid_b * C_out * W_out + oc_idx[:, None] * W_out + out_pos[None, :]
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
        # Use nn.Conv1d for parameter initialization to match reference exactly
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C_in, W = x.shape
        C_out = self.conv1d.out_channels
        K = self.conv1d.kernel_size[0]
        stride = self.conv1d.stride[0]
        padding = self.conv1d.padding[0]
        dilation = self.conv1d.dilation[0]

        W_out = (W + 2 * padding - dilation * (K - 1) - 1) // stride + 1

        out = torch.empty((B, C_out, W_out), dtype=x.dtype, device=x.device)

        weight = self.conv1d.weight
        bias = self.conv1d.bias

        BLOCK_OC = 16
        BLOCK_T = 32

        grid = (B, triton.cdiv(C_out, BLOCK_OC), triton.cdiv(W_out, BLOCK_T))
        _conv1d_kernel[grid](
            x, weight, bias, out,
            B, C_out, W, W_out,
            stride, padding, dilation,
            C_in=C_in,
            K=K,
            BLOCK_OC=BLOCK_OC,
            BLOCK_T=BLOCK_T,
        )
        return out
