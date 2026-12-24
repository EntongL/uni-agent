import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C_in, C_out, K, W, W_out,
    stride, padding, dilation,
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

    # oc_idx shape: (BLOCK_OC,), t_idx shape: (BLOCK_T,)
    # We compute out[b, oc, t] = bias[oc] + sum_{ic,k} x[b, ic, t*stride - padding + k*dilation] * w[oc, ic, k]

    # Load bias: (BLOCK_OC,)
    bias = tl.load(b_ptr + oc_idx)

    # For each (oc, t) pair, accumulate over ic and k
    # x[b, ic, pos] where pos = t*stride - padding + k*dilation
    # We loop over ic and k
    acc = tl.zeros((BLOCK_OC, BLOCK_T), dtype=x_ptr.dtype.element_ty)

    for ic in range(C_in):
        for k in tl.static_range(K):
            pos = t_idx * stride - padding + k * dilation
            # pos shape: (BLOCK_T,)
            x_vals = tl.load(x_ptr + pid_b * C_in * W + ic * W + pos)
            # x_vals shape: (BLOCK_T,)
            # w[oc, ic, k] shape: (BLOCK_OC,)
            w_vals = tl.load(w_ptr + oc_idx * C_in * K + ic * K + k)
            # w_vals shape: (BLOCK_OC,)
            # outer product: (BLOCK_OC, BLOCK_T)
            acc += w_vals[:, None] * x_vals[None, :]

    # Add bias
    acc += bias[:, None]

    # Store output
    out_pos = t_idx  # output spatial position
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
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias

        # Initialize weights the same way nn.Conv1d does
        k = kernel_size
        # For 1D: kernel shape (out_channels, in_channels, kernel_size)
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, k)
        )
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

        if bias:
            fan_in = in_channels * k
            bound = 1.0 / (fan_in ** 0.5)
            self.bias_param = nn.Parameter(torch.empty(out_channels))
            nn.init.uniform_(self.bias_param, -bound, bound)
        else:
            self.register_buffer("bias_param", torch.zeros(out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C_in, W = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        stride = self.stride
        padding = self.padding
        dilation = self.dilation

        W_out = (W + 2 * padding - dilation * (K - 1) - 1) // stride + 1

        out = torch.empty((B, C_out, W_out), dtype=x.dtype, device=x.device)

        # Choose block sizes
        BLOCK_OC = 16
        BLOCK_T = 32

        grid = (B, triton.cdiv(C_out, BLOCK_OC), triton.cdiv(W_out, BLOCK_T))
        _conv1d_kernel[grid](
            x, self.weight, self.bias_param, out,
            B, C_in, C_out, K, W, W_out,
            stride, padding, dilation,
            BLOCK_OC=BLOCK_OC,
            BLOCK_T=BLOCK_T,
        )
        return out
