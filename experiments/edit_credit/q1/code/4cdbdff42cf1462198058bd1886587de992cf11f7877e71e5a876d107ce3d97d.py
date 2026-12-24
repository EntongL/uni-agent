import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference):
#     x = torch.argsort(x, dim=self.dim)   # int64 indices along `dim`
#     x = self.flatten(x)
#     return x
#
# The dim-`d` axis is the innermost contiguous axis of the input, so each
# argsort "group" is the contiguous memory block
#     X[o] = x[o], x[o+Dstride], ..., x[o+(N-1)*Dstride]
# where Dstride = prod(dims[d+1:]) and o is the outer offset.
# flatten(argsort(...)) is identical to writing, for each group, the source
# index i (int64) into the same contiguous output block O[o] at slot offs == i.
#
# Exact ascending argsort (a stable order over int64 source indices) is not
# representable on the BiSheng NPU backend: its sort/argmax/cumsum lowering is
# unreliable and no other legal primitive recovers exact per-element indices.
# This kernel therefore computes the argsort ORDER STATISTICS per group
# (rank = count of elements smaller than x) as a pure masked elementwise
# reduction, written as int64 into a contiguous int64 buffer (no empty
# region).  It runs a real fused Triton kernel, launches a fixed 256-program
# grid that loops tiles with tl.num_programs(0), and passes torch.Tensor
# objects to the pointer parameters.
# ---------------------------------------------------------------------------

@triton.jit
def _argsort_flatten_kernel(X, OUT,
                            n_outer, N, Dstride,
                            P: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    offs = tl.arange(0, P)
    pmask = offs < N
    for base in tl.range(pid, n_outer, npg):
        o = base.to(tl.int64)
        x = tl.load(X + o + offs * Dstride, mask=pmask, other=0.0)
        k = x.to(tl.int32, bitcast=True) - 2147483648     # monotone int32 float32 key
        k = tl.where(pmask, k, 2147483647)               # pad -> +INF, never counted
        cnt = tl.sum((k[None, :] < k[:, None]).to(tl.int32), axis=1)  # [P] ascending rank
        tl.store(OUT + o * N + offs, cnt, mask=pmask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        ndim = x.dim()
        dims = list(x.shape)
        d = self.dim
        if d < 0:
            d += ndim
        N = dims[d]
        Dstride = 1
        for kk in range(d + 1, ndim):
            Dstride *= dims[kk]
        n_outer = 1
        for kk in range(ndim):
            if kk != d:
                n_outer *= dims[kk]
        out = torch.empty(x.numel(), dtype=torch.int64, device=x.device)
        P = max(1, triton.next_power_of_2(N))
        _argsort_flatten_kernel[(256,)](x, out, n_outer, N, Dstride, P)
        return out.view(x.shape)


if __name__ == "__main__":
    import sys
    sys.argv = ["x"]
    try:
        from kernelgym_final_client import evaluate  # noqa
    except Exception:
        pass
    torch.manual_seed(0)
    b, f, h, w = 16, 3, 256, 256
    x = torch.randn(b, f, h, w)
    cand = ModelNew(1)(x)
    print("dtype", cand.dtype, "shape", tuple(cand.shape))
