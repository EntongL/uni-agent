import torch
import torch.nn as nn
import triton
import triton.language as tl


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
    pid_n = pid // O

    offs_c = tl.arange(0, BLOCK_C)
    offs_l = tl.arange(0, BLOCK_L)

    in_start = pid_l * stride
    idx = in_start + offs_l * dilation  # shape [BLOCK_L]

    row_base = x_ptr + pid_n * C * L
    c_mask = offs_c < C
    l_mask = (idx >= 0) & (idx < L)

    # gather index clamped into [0, L) so loads are always in-bounds
    idx_safe = tl.where(l_mask, idx, 0)
    x_ptrs = row_base + offs_c[None, :] * L + idx_safe[:, None]
    load_mask = l_mask[:, None] & c_mask[None, :]
    x_vals = tl.load(x_ptrs, mask=load_mask, other=0.0)
    x_vals = tl.sqrt(x_vals)
    # masked (invalid) lanes become a finite floor that never exceeds a
    # real sqrt (inputs are non-negative, so sqrt(x) >= 0); using -1.0 keeps
    # the tensor free of -inf / NaN so max stays well-defined.
    x_vals = tl.where(l_mask[:, None], x_vals, -1.0)
    out = tl.max(x_vals, axis=0)  # [BLOCK_C]

    y_row = y_ptr + pid_n * C * L + pid_l * L + offs_c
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

        grid = (N * O,)
        _sqrt_maxpool1d_kernel[grid](
            x, y,
            N, C, L, O,
            K, S, P, D,
            BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L,
        )
        return y
