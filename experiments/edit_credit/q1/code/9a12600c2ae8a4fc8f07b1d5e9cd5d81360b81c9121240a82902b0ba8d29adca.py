import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    x_ptr, out_ptr,
    L, Lout,
    K, S, P, D,
    BLOCK_L: tl.constexpr,
):
    bc = tl.program_id(0)
    base = bc * L
    obase = bc * Lout
    jj = (K - 1) * D

    # Per output position, the receptive window spans
    # [o*S - P, o*S - P + jj]. For the last output positions this upper
    # bound exceeds the per-row length L, and without a bound clamp it
    # would spill into the following (b,c) row of the contiguous tensor
    # and read uninitialized / NaN memory. Clamping pos to [0, L) keeps
    # every read inside this row, exactly matching nn.MaxPool1d.
    for o in tl.range(0, Lout):
        j = tl.arange(0, BLOCK_L)
        lo = o * S - P
        hi = lo + jj
        p0 = tl.maximum(0, lo)
        p1 = tl.minimum(L, hi)
        idx = tl.minimum(p1, p0 + j)
        mask = (idx >= 0) & (idx < L)
        x = tl.load(x_ptr + base + idx, mask=mask, other=float("-inf"))
        m = tl.max(tl.sqrt(x), 0)
        omask = (o < Lout)
        tl.store(out_ptr + obase + o, m, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.K = int(kernel_size)
        self.S = int(stride)
        self.P = int(padding)
        self.D = int(dilation)

    def forward(self, x):
        x = x.contiguous()
        B, C, L = x.shape
        K, S, P, D = self.K, self.S, self.P, self.D
        Lout = (L + 2 * P - D * (K - 1) - 1) // S + 1
        out = torch.empty((B, C, Lout), device=x.device, dtype=x.dtype)

        # Fixed grid of (B*C) programs, one per row; each program loops
        # over its Lout output positions with tl.range. B*C stays far
        # below the 65535 program limit.
        grid = (B * C,)
        BLOCK_L = triton.next_power_of_2(K)
        _sqrt_maxpool1d_kernel[grid](
            x, out,
            L, Lout,
            K, S, P, D,
            BLOCK_L=BLOCK_L,
        )
        return out
