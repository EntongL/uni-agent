import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(X, Out, S0, S1, S2, S3,
                        BLOCK: tl.constexpr):
    # One program per output element (i, j). Reduce x over the last axis (dim-3)
    # for the fixed (i, j) row: first-occurrence argmax, then sinc.
    i = tl.program_id(0)
    j = tl.program_id(1)
    base = X + i * S1 * S2 * S3 + j * S2 * S3

    mval = tl.full((), float("-inf"), tl.float32)
    mpos = tl.zeros((), tl.int32)
    for s in tl.range(0, S3, BLOCK):
        offs = s + tl.arange(0, BLOCK)
        vals = tl.load(base + offs)
        tmax = tl.max(vals, axis=0)
        if tmax > mval:
            mval = tmax
            mpos = s + tl.argmax(vals, axis=0)

    pi = 3.141592653589793
    mi = mpos.to(tl.float32)
    tl.store(Out + i * S1 + j, tl.sin(mi * pi) / (mi * pi + 1.0))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        S0, S1, S2, S3 = x.shape
        x = x.contiguous()
        out = torch.empty((S0, S1), device=x.device, dtype=torch.float32)
        _argmax_sinc_kernel[(S0, S1)](x, out, S0, S1, S2, S3, BLOCK=triton.next_power_of_2(S3))
        return out
