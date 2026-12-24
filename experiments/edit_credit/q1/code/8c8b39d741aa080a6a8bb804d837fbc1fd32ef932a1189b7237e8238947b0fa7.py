import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_relu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C_in, C_out, L, L_out,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """
    Direct conv1d + ReLU kernel.
    Each program handles one (batch, out_channel) and a tile of output positions.
    out[b, oc, t] = relu( bias[oc] + sum_ic sum_k x[b, ic, t+k] * w[oc, ic, k] )
    """
    pid_t = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_b = tl.program_id(2)

    # output tile positions
    t_start = pid_t * BLOCK_T
    t_offsets = t_start + tl.arange(0, BLOCK_T)
    t_mask = t_offsets < L_out

    acc = tl.zeros((BLOCK_T,), dtype=x_ptr.dtype.element_ty)

    # loop over in_channels
    for ic in range(C_in):
        # loop over kernel size (unrolled via static_range since K is constexpr)
        for k in tl.static_range(K):
            # load weight scalar: w[oc, ic, k]
            w_val = tl.load(w_ptr + pid_oc * (C_in * K) + ic * K + k)
            # load x slice: x[b, ic, t_start + t_offsets + k]
            x_offsets = pid_b * (C_in * L) + ic * L + (t_start + t_offsets + k)
            x_vals = tl.load(x_ptr + x_offsets, mask=t_mask, other=0.0)
            acc += x_vals * w_val

    # add bias
    bias_val = tl.load(b_ptr + pid_oc)
    acc += bias_val

    # ReLU
    acc = tl.maximum(acc, 0.0)

    # store
    out_offsets = pid_b * (C_out * L_out) + pid_oc * L_out + t_offsets
    tl.store(out_ptr + out_offsets, acc, mask=t_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.bias_shape = bias_shape
        self.conv1d_weights = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.conv1d_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        L_out = L - K + 1  # padding=0

        out = torch.empty((B, C_out, L_out), device=x.device, dtype=x.dtype)

        BLOCK_T = 64
        grid = (triton.cdiv(L_out, BLOCK_T), C_out, B)

        _conv1d_relu_kernel[grid](
            x, self.conv1d_weights, self.conv1d_bias, out,
            B, C_in, C_out, L, L_out,
            K=K,
            BLOCK_T=BLOCK_T,
        )

        return out
