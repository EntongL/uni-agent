import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT,
                     S, C, D,
                     CD, CD_S, S_C_D):
    # Correct full-grid max-reduction + log2 over the channel axis (dim=2).
    #
    #   OUT[r, s, 0, d] = log2( max_{c in [0, C)} X[r, s, c, d] )
    #
    #   grid = (R, S, D);  pid0 = r, pid1 = s, pid2 = d.
    #   Each program reduces over the 512 channel values for one (r, s, d)
    #   using scalar tl.load + tl.max(axis=0) and stores one output element.

    r = tl.program_id(0)
    s = tl.program_id(1)
    d = tl.program_id(2)

    c_off = tl.arange(0, C)

    # X[r, s, c, d] contiguous over c: base = (r*S + s)*C*D + d, stride D over c
    base = (r * S + s) * CD_S + d
    x_ptr = X + base + c_off * D

    tile = tl.load(x_ptr)               # [C]
    rowmax = tl.max(tile, axis=0)       # scalar
    r2 = tl.log2(rowmax)                # scalar

    # OUT[r, s, 0, d]: base = (r*S + s)*D + d
    out_ptr = OUT + (r * S + s) * D + d
    tl.store(out_ptr, r2)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        R, S, C, D = x.shape
        x = x.contiguous()
        out = torch.empty((R, S, 1, D), device=x.device, dtype=x.dtype)

        grid = (R, S, D)
        _max_log2_kernel[grid](x, out, S, C, D,
                               CD=C * D, CD_S=S * C * D, S_C_D=S * C * D)
        return out
