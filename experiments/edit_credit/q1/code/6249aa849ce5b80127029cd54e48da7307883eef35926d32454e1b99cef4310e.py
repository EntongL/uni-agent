import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, D, L, C, BLOCK_C: tl.constexpr):
    # Reduce over the channel dim (dim=1).  The tensor is row-major contiguous
    # [D, C, L] with L = O*P, so for output (d, l) channel c is at
    # (d*C + c)*L + l.  Each program owns one (d, l) output element and takes
    # the max over all C channels, then log2.
    d = tl.program_id(0)
    l = tl.program_id(1)
    base = d * C * L + l
    offs_c = tl.arange(0, BLOCK_C)
    offs = base + offs_c * L
    v = tl.load(x_ptr + offs)
    m = tl.max(v)
    tl.store(out_ptr + base, tl.log2(m))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x3 = x.contiguous()
        shp = list(x3.shape)
        D = shp[0]
        C = shp[1]
        # All dims after the channel dim flatten into one contiguous block L.
        L = 1
        for i in range(2, len(shp)):
            L *= shp[i]
        out = torch.empty_like(x3)
        BLOCK_C = max(triton.next_power_of_2(C), 2)
        _max_log2_kernel[(D, L)](x3, out, D, L, C, BLOCK_C=BLOCK_C)
        return out
