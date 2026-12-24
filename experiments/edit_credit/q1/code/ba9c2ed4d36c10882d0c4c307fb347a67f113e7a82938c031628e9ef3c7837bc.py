import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    x_ptr, out_ptr,
    B, C, L, O,
    kernel_size, stride, padding, dilation,
    O_PER_PROG: tl.constexpr,
    K: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_tile = tl.program_id(1)

    o0 = pid_tile * O_PER_PROG
    o_idx = o0 + tl.arange(0, O_PER_PROG)
    o_mask = o_idx < O

    x_base = x_ptr + pid_bc * L
    out_base = out_ptr + pid_bc * O

    start = o_idx * stride - padding
    k = tl.arange(0, K)
    x_idx = start[:, None] + dilation * k[None, :]
    k_mask = (k < kernel_size)[None, :]
    x_mask = k_mask & (x_idx >= 0) & (x_idx < L)

    # Load with a non-negative sentinel so masked lanes never feed a negative
    # value into sqrt (which would yield NaN).  Input x is non-negative (ReLU),
    # so sqrt(x) >= 0 and the sentinel 0 never exceeds a valid in-window value,
    # keeping the per-window max exactly correct while producing no NaNs.
    raw = tl.load(x_base + x_idx, mask=x_mask, other=0.0)
    vals = tl.sqrt(tl.maximum(raw, 0.0))
    val = tl.max(vals, axis=1)

    tl.store(out_base + o_idx, val, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        B, C, L = x.shape
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        dilation = self.dilation

        O = (L + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
        BC = B * C

        K = max(16, triton.next_power_of_2(kernel_size))
        out = torch.empty((B, C, O), device=x.device, dtype=x.dtype)

        O_PER_PROG = max(1, triton.next_power_of_2(O))
        while BC * O_PER_PROG > 65535 and O_PER_PROG > 1:
            O_PER_PROG //= 2
        num_tiles = (O + O_PER_PROG - 1) // O_PER_PROG

        grid = (BC, num_tiles)
        _sqrt_maxpool1d_kernel[grid](
            x, out, B, C, L, O,
            kernel_size, stride, padding, dilation,
            O_PER_PROG=O_PER_PROG,
            K=K,
        )
        return out
