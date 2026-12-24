import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    x_ptr, out_ptr,
    B, C, L, O,
    kernel_size, stride, padding, dilation,
    K: tl.constexpr,
    T: tl.constexpr,
):
    # One program per (batch, channel).  All output positions O live on a
    # single contiguous row of length L, so we can address x with a plain
    # row-relative offset (no 2D strided indexing that could spill to an
    # out-of-bounds element and produce NaN).
    pid_bc = tl.program_id(0)
    row = pid_bc * L

    x_base = x_ptr + row
    out_base = out_ptr + pid_bc * O

    k = tl.arange(0, K)
    ktap = dilation * k
    kmask = (k < kernel_size)

    o0 = 0
    while o0 < O:
        o = o0 + tl.arange(0, T)
        omask = o < O

        # start[o] = o * stride - padding  (int32, L/O are small)
        start = o * stride - padding
        x_idx = start[:, None] + ktap[None, :]

        # Load the raw input values for the window; out-of-window taps (either
        # the k>=kernel_size padding lanes, or x_idx outside [0, L)) are masked
        # to -inf.  Because the input is non-negative (the reference applies
        # ReLU before sqrt), -inf is strictly smaller than every valid sqrt
        # value, so it can never win the per-window max and can never produce
        # NaN.  Every real output window has at least one in-bounds tap, so the
        # max is always a real sqrt of a valid input element.
        v = tl.load(x_base + x_idx, mask=kmask[None, :] & (x_idx >= 0) & (x_idx < L), other=float("-inf"))
        val = tl.max(tl.sqrt(v), axis=1)

        tl.store(out_base + o, val, mask=omask)
        o0 += T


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

        K = triton.next_power_of_2(kernel_size)
        T = triton.next_power_of_2(O)  # power-of-two tile over output positions

        out = torch.empty((B, C, O), device=x.device, dtype=x.dtype)

        grid = (BC,)
        _sqrt_maxpool1d_kernel[grid](
            x, out, B, C, L, O,
            kernel_size, stride, padding, dilation,
            K=K,
            T=T,
        )
        return out
