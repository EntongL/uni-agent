import torch
import triton
import triton.language as tl


@triton.jit
def _maxlog2_kernel(X, Out, D3, BLOCK: tl.constexpr):
    # One program per max-reduction row.  All pointer arithmetic stays int32:
    # offs in [0, D3), n*D3 <= ~7e9 fits int32, row <= ~7e9 fits int32.
    n = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(X + n * D3 + offs)
    m = tl.max(x, axis=0)
    m = tl.log2(m)
    tl.store(Out + n * D3 + offs, m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        D0, D1, D2, D3 = x.shape
        N = D0 * D2 * D3
        out = torch.empty((D0, 1, D2, D3), device=x.device, dtype=x.dtype)

        BLOCK = triton.next_power_of_2(D3)
        _maxlog2_kernel[(N,)](x, out, D3, BLOCK=BLOCK)
        return out
