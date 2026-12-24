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

    # Source position in x for each (output lane, kernel tap).
    start = o_idx * stride - padding
    k = tl.arange(0, K)
    x_idx = start[:, None] + dilation * k[None, :]
    x_mask = (k < kernel_size)[None, :] & (x_idx >= 0) & (x_idx < L)

    # Masked load: out-of-window taps are excluded from the reduction and never
    # reach the sqrt, so no NaN can be produced.  With x >= 0 the masked max of
    # sqrt(x) equals the reference sqrt-then-maxpool exactly.
    x = tl.load(x_base + x_idx, mask=x_mask, other=0.0)
    s = tl.sqrt(x)
    sm = tl.where(x_mask, s, 0.0)
    val = tl.max(sm, axis=1)
    val = tl.where(x_mask[:, 0], val, 0.0)

    tl.store(out_base + o_idx, val, mask=o_mask)


def _pick_o_per_prog(O, BC, cap=32768):
    # Largest power-of-two tile that keeps the program grid under `cap` while
    # dividing O evenly, so every launched program covers only real output
    # positions (no dead trailing lanes).  Falls back to O itself.
    t = triton.next_power_of_2(O)
    if t == O:
        return O
    while t > 1 and (BC * t > cap or O % t != 0):
        t //= 2
    if O % t == 0:
        return t
    return O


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
        out = torch.empty((B, C, O), device=x.device, dtype=x.dtype)

        o_per_prog = _pick_o_per_prog(O, BC)
        num_tiles = O // o_per_prog

        grid = (BC, num_tiles)
        _sqrt_maxpool1d_kernel[grid](
            x, out, B, C, L, O,
            kernel_size, stride, padding, dilation,
            O_PER_PROG=o_per_prog,
            K=K,
        )
        return out
