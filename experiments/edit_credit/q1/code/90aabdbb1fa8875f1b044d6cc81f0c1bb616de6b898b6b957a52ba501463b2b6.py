import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, C, stride_c, BLOCK_C: tl.constexpr):
    # Single-shot reduction over the channel dim (dim=1), stride `stride_c`.
    # Each program owns one output element at flattened position `pid`;
    # channel c lives at x_ptr + pid*stride_c + c*stride_c.  All C channel
    # values are loaded into one register tile and reduced, then log2 is taken.
    pid = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_C)
    mask = offs_c < C
    offs = pid * stride_c + offs_c * stride_c
    v = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))
    m = tl.max(v)
    m = tl.where(m == float('-inf'), 0.0, m)
    tl.store(out_ptr + pid, tl.log2(m))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x3 = x.contiguous()
        shp = list(x3.shape)
        C = shp[1]
        # Contiguous row-major stride for dim=1: product of all dims after it.
        stride_c = 1
        for i in range(2, len(shp)):
            stride_c *= shp[i]
        # All other dims flatten into one contiguous block of N elements; the
        # max is taken over C (dim=1) which carries stride_c between elements.
        N = 1
        for i in range(len(shp)):
            if i != 1:
                N *= shp[i]
        out = torch.empty_like(x3)
        BLOCK_C = max(triton.next_power_of_2(C), 2)
        _max_log2_kernel[(N,)](x3, out, C, stride_c, BLOCK_C=BLOCK_C)
        return out
