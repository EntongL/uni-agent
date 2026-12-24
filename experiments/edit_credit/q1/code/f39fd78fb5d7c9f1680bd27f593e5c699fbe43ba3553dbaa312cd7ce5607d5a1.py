import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference computes sqrt(x) then nn.MaxPool1d on a contiguous (N, C, L) tensor.
# torch pooling (and thus nn.MaxPool1d) operates in NCLH order: it treats the
# tensor as (N, C, L) where each (n, c) row x[n, c, :] is contiguous (stride L)
# and the pooled axis is the last dim.  So output[n, c, o] =
#   max_{d} sqrt(x[n, c, o*S + d*D - P])
# with element offset (n*L + c)*L + pos.  NOTE: this is NOT the NCHW offset
# (n*C*L + c*L + pos) -- using that is the classic stride bug.
@triton.jit
def _sqrt_maxpool1d_kernel(
    x_ptr, y_ptr,
    N, C, L, O,
    kernel_size, stride, padding, dilation,
    BLOCK_C: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_l = pid % O
    pid_nc = pid // O
    pid_n = pid_nc // C
    pid_c = pid_nc % C

    offs_c = tl.arange(0, BLOCK_C)
    offs_l = tl.arange(0, BLOCK_L)

    in_start = pid_l * stride
    idx = in_start + offs_l * dilation  # shape [BLOCK_L]

    c_mask = offs_c < C
    l_mask = (idx >= 0) & (idx < L)

    # row (n, c) base offset: (n*L + c) * L
    row_base = x_ptr + (pid_n * L + pid_c) * L
    idx_safe = tl.where(l_mask, idx, 0)
    x_ptrs = row_base + offs_c[None, :] * L + idx_safe[:, None]
    load_mask = l_mask[:, None] & c_mask[None, :]
    x_vals = tl.load(x_ptrs, mask=load_mask, other=0.0)
    x_vals = tl.sqrt(x_vals)
    # padded/invalid taps become a finite floor (-1) that never exceeds a real
    # sqrt (inputs are non-negative -> sqrt(x) >= 0); keeps tensor NaN/inf free.
    x_vals = tl.where(l_mask[:, None], x_vals, -1.0)
    out = tl.max(x_vals, axis=0)  # [BLOCK_C]

    y_row = y_ptr + (pid_n * L + pid_c) * L + pid_l * L + offs_c
    tl.store(y_row, out, mask=c_mask)


def _out_len(L, kernel_size, stride, padding, dilation):
    return (L + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        N, C, L = x.shape
        K = self.kernel_size
        S = self.stride
        P = self.padding
        D = self.dilation

        O = _out_len(L, K, S, P, D)
        y = torch.empty((N, C, O), dtype=x.dtype, device=x.device)

        BLOCK_C = 16
        BLOCK_L = max(K, triton.next_power_of_2(K))

        grid = (N * C * O,)
        _sqrt_maxpool1d_kernel[grid](
            x, y,
            N, C, L, O,
            K, S, P, D,
            BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L,
        )
        return y
