import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    x_ptr, out_ptr,
    L, O,
    kernel_size, stride, padding, dilation,
    K: tl.constexpr,
    T: tl.constexpr,
):
    # One program per (batch, channel).  The (b, c) row of x is a contiguous
    # block of L elements, so x is addressed with a plain row-relative offset.
    pid_bc = tl.program_id(0)
    row = pid_bc * L

    x_base = x_ptr + row
    out_base = out_ptr + pid_bc * O

    k = tl.arange(0, K)
    ktap = dilation * k
    kmask = (k < kernel_size)

    # The reference input is F.relu(randn) -> strictly non-negative, so
    # sqrt(x) is finite and >= 0 for every in-bounds element.  We therefore
    # never need -inf as a sentinel (which is unreliable / NaN-prone on this
    # backend).  Out-of-window taps are zeroed *before* sqrt; since 0.0 <= any
    # real non-negative sqrt value, zero padding can only tie (never exceed) a
    # genuine tap, and every real output window contains at least one valid
    # tap, so max(sqrt(zeroed_window)) == max(sqrt(valid_taps)) exactly.
    o0 = 0
    while o0 < O:
        o = o0 + tl.arange(0, T)
        omask = o < O

        start = o * stride - padding
        x_idx = start[:, None] + ktap[None, :]
        valid = kmask[None, :] & (x_idx >= 0) & (x_idx < L)

        v = tl.load(x_base + x_idx, mask=valid, other=0.0)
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
            x, out, L, O,
            kernel_size, stride, padding, dilation,
            K=K,
            T=T,
        )
        return out
