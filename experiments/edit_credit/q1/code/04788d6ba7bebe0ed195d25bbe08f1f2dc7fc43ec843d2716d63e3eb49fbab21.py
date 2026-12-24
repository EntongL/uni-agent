import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_softmax_fused_v2(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C_in, L, C_out, K, L_out,
    stride_val, padding_val, dilation_val,
    BLOCK_C_OUT: tl.constexpr,
    CIN_K_CONST: tl.constexpr,
    C_IN_CONST: tl.constexpr,
    K_CONST: tl.constexpr,
):
    pid = tl.program_id(0)
    l_out = pid % L_out
    n = pid // L_out

    c_out_idx = tl.arange(0, BLOCK_C_OUT)

    # Accumulate conv output by explicitly iterating over c_in and k
    # y[c_out] = bias[c_out] + sum_{ci, kk} w[c_out, ci, kk] * x[n, ci, l_out*stride + kk*dil - pad]
    # We'll load x values for each (ci, kk) pair and accumulate

    # Load bias
    bias = tl.load(b_ptr + c_out_idx)
    y = bias

    # For each (ci, kk) in the small kernel, load x and w, accumulate
    # ci ranges [0, C_IN_CONST), kk ranges [0, K_CONST)
    # We unroll using tl.static_range
    for ci in tl.static_range(C_IN_CONST):
        for kk in tl.static_range(K_CONST):
            in_pos = l_out * stride_val + kk * dilation_val - padding_val
            # Load x[n, ci, in_pos] - scalar per (n, l_out) but we need it for all c_out
            # x value is the same for all c_out, so load as scalar
            x_val = tl.load(x_ptr + n * C_in * L + ci * L + in_pos)
            # Load w[c_out, ci, kk] - vector of size BLOCK_C_OUT
            w_vals = tl.load(w_ptr + c_out_idx * CIN_K_CONST + ci * K_CONST + kk)
            y += w_vals * x_val

    # Softmax over C_out
    y_max = tl.max(y, axis=0)
    exp_y = tl.exp(y - y_max)
    exp_sum = tl.sum(exp_y, axis=0)
    softmax_y = exp_y / exp_sum

    out_offsets = n * C_out * L_out + c_out_idx * L_out + l_out
    tl.store(out_ptr + out_offsets, softmax_y)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )
        self.softmax = nn.Softmax(dim=1)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        N, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        stride_val = self.stride
        padding_val = self.padding
        dilation_val = self.dilation

        eff_K = (K - 1) * dilation_val + 1
        L_out = (L + 2 * padding_val - eff_K) // stride_val + 1

        CIN_K_CONST = C_in * K
        BLOCK_C_OUT = triton.next_power_of_2(C_out)

        out = torch.empty((N, C_out, L_out), dtype=x.dtype, device=x.device)
        w = self.conv1d.weight
        b = self.conv1d.bias

        grid = (N * L_out,)
        _conv1d_softmax_fused_v2[grid](
            x, w, b, out,
            N, C_in, L, C_out, K, L_out,
            stride_val, padding_val, dilation_val,
            BLOCK_C_OUT=BLOCK_C_OUT,
            CIN_K_CONST=CIN_K_CONST,
            C_IN_CONST=C_in,
            K_CONST=K,
        )
        return out
