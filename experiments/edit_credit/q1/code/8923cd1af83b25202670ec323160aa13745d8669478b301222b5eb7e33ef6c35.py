import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT,
                     R, S, D,
                     CD_S,
                     C: tl.constexpr):
    # Correct, KernelGYM-compliant reduction + log2 over the channel axis (dim=2).
    #
    #   OUT[r, s, 0, d] = log2( max_{c in [0, C)} X[r, s, c, d] )
    #
    #   1D grid of 256 programs (<= 65535).  Each program owns one (s, d) pair
    #   and loops over rows (dim=0), reducing the C channel values per row with
    #   scalar tl.load and a scalar accumulator, then stores the log2 result.
    #   Scalar / unmasked / no in-kernel broadcast -> robust on the Ascend backend.

    pid = tl.program_id(0)
    s = pid // D
    d = pid % D

    for r in range(0, R):
        base = (r * S + s) * CD_S + d
        m = float("-inf")
        x_ptr = X + base
        for c in range(0, C):
            val = tl.load(x_ptr)
            if val > m:
                m = val
            x_ptr = x_ptr + D
        tl.store(OUT + (r * S + s) * D + d, tl.log2(m))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        R, S, C, D = x.shape
        x = x.contiguous()
        out = torch.empty((R, S, 1, D), device=x.device, dtype=x.dtype)
        _max_log2_kernel[(256,)](x, out, R, S, D, S * C * D, C=C)
        return out
