import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_softmax_fused(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C_in, L, C_out, K, L_out,
    CIN_K,  # C_in * K
    stride, padding, dilation,
    BLOCK_C_OUT: tl.constexpr,
    BLOCK_PK: tl.constexpr,
):
    pid = tl.program_id(0)
    l_out = pid % L_out
    n = pid // L_out

    # Build pk indices: pk = c_in * K + k
    pk_idx = tl.arange(0, BLOCK_PK)
    c_in_from_pk = pk_idx // K
    k_from_pk = pk_idx % K
    pk_mask = pk_idx < CIN_K

    # Input position: l_out * stride + k * dilation - padding
    in_pos = l_out * stride + k_from_pk * dilation - padding
    # Mask: valid pk AND in_pos in [0, L)
    x_mask = pk_mask & (in_pos >= 0) & (in_pos < L)

    # Load x_patch as 1D vector of size BLOCK_PK
    # x[n, c_in, in_pos]
    x_offsets = n * C_in * L + c_in_from_pk * L + in_pos
    x_patch = tl.load(x_ptr + x_offsets, mask=x_mask, other=0.0)

    # Load w_2d: (BLOCK_C_OUT, BLOCK_PK)
    # w[c_out, c_in, k] stored as w[c_out * C_in*K + c_in*K + k]
    c_out_idx = tl.arange(0, BLOCK_C_OUT)
    w_offsets = c_out_idx[:, None] * CIN_K + pk_idx[None, :]
    w_mask = (c_out_idx[:, None] < C_out) & (pk_mask[None, :])
    w_2d = tl.load(w_ptr + w_offsets, mask=w_mask, other=0.0)

    # Load bias
    bias_mask = c_out_idx < C_out
    bias = tl.load(b_ptr + c_out_idx, mask=bias_mask, other=0.0)

    # Compute conv output: y[c_out] = sum_pk(w_2d[c_out, pk] * x_patch[pk]) + bias[c_out]
    y = tl.sum(w_2d * x_patch[None, :], axis=1) + bias

    # Softmax over C_out dimension (only valid c_out < C_out)
    c_out_valid = c_out_idx < C_out
    y_safe = tl.where(c_out_valid, y, float('-inf'))
    y_max = tl.max(y_safe, axis=0)
    exp_y = tl.exp(y_safe - y_max)
    exp_sum = tl.sum(exp_y, axis=0)
    softmax_y = exp_y / exp_sum

    # Store output: out[n, c_out, l_out]
    out_offsets = n * C_out * L_out + c_out_idx * L_out + l_out
    out_mask = c_out_idx < C_out
    tl.store(out_ptr + out_offsets, softmax_y, mask=out_mask)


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
        stride = self.stride
        padding = self.padding
        dilation = self.dilation

        # Effective kernel size with dilation
        eff_K = (K - 1) * dilation + 1
        L_out = (L + 2 * padding - eff_K) // stride + 1

        CIN_K = C_in * K
        BLOCK_C_OUT = triton.next_power_of_2(C_out)
        BLOCK_PK = triton.next_power_of_2(CIN_K)

        out = torch.empty((N, C_out, L_out), dtype=x.dtype, device=x.device)

        w = self.conv1d.weight  # (C_out, C_in, K)
        b = self.conv1d.bias    # (C_out,)

        grid = (N * L_out,)
        _conv1d_softmax_fused[grid](
            x, w, b, out,
            N, C_in, L, C_out, K, L_out,
            CIN_K,
            stride, padding, dilation,
            BLOCK_C_OUT=BLOCK_C_OUT,
            BLOCK_PK=BLOCK_PK,
        )
        return out
