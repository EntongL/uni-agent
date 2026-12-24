import torch
import triton
import triton.language as tl


# 256-value sort network (bitonic sort) over a 16x16 tile.
# Each (i, j) element participates in a fixed sequence of compares with a
# deterministic partner, so the whole sort is expressed as independent
# vectorized tl.where reductions - no data-dependent control flow.
@triton.jit
def _sort_network_kernel(x_ptr, out_ptr, N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + row * N + offs)

    for p in tl.static_range(1, 5):
        m = 1 << (p + 1)
        for q in tl.static_range(0, p):
            k = 1 << q
            j = offs
            for s in tl.static_range(k, m, 2 * k):
                a = j ^ s
                xa = tl.reshape(tl.load(x_ptr + row * N + a), (16, 16))
                x = tl.reshape(tl.where(j[None, :] < a[None, :],
                                        tl.minimum(x, xa),
                                        tl.maximum(x, xa)), N)

    tl.store(out_ptr + row * N + offs, x)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, weight_shape):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[1]
        out = torch.empty_like(x)
        _sort_network_kernel[(x.shape[0],)](x, out, N)
        return out
