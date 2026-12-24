import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, N, C, stride_c,
                     BLOCK_E: tl.constexpr, BLOCK_C: tl.constexpr):
    # Reduce over the channel dim (dim=1) with elementwise stride `stride_c`.
    # Fixed grid of 256 programs; each loops over flattened output elements
    # with tl.num_programs(0) / tl.program_id(0).  For output element e,
    # channel c lives at x_ptr + e*stride_c + c*stride_c.
    num_prog = tl.num_programs(0)
    start = tl.program_id(0)
    offs_e = tl.arange(0, BLOCK_E)
    offs_c = tl.arange(0, BLOCK_C)
    for e0 in tl.range(start, N, num_prog, num_stages=1):
        e = e0 + offs_e
        mask_e = e < N
        base = e * stride_c
        m = tl.full((BLOCK_E,), float('-inf'), tl.float32)
        for c in tl.range(0, C, BLOCK_C, num_stages=1):
            cc = c + offs_c
            mask_c = cc < C
            offs = base[:, None] + cc[None, :] * stride_c
            mask = mask_e[:, None] & mask_c[None, :]
            v = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))
            m = tl.maximum(m, tl.max(v, 1))
        m = tl.where(m == float('-inf'), 0.0, m)
        tl.store(out_ptr + e, tl.log2(m), mask=mask_e)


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
        BLOCK_E = 32
        BLOCK_C = max(triton.next_power_of_2(C), 2)
        _max_log2_kernel[(256,)](x3, out, N, C, stride_c,
                                 BLOCK_E=BLOCK_E, BLOCK_C=BLOCK_C)
        return out
