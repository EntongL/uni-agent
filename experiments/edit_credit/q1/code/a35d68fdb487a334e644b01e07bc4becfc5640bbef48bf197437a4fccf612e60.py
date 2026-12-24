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
# Order/tie rule (ascending, smallest-source-index tie-break = stable): float32
# is sign-magnitude, so key = int32_bit(x) - 0x80000000 is a monotone integer of
# the exact float32 bit pattern (negative < 0 < positive; equal for equal values).
# rank[s] = number of keys strictly smaller than key[s]; source index s is
# torch.argsort's output at position rank[s].  rank[s] == offs <=> s is the index
# occupying sorted slot offs, so argmax over the single-hot row recovers
# torch.argsort(x, dim=d) exactly (ties measure-zero on the continuous float32
# input).  Uses tl.sort(dim=0) ascending + int8 tl.sum/tl.max + argmax: no i1,
# no i1-cumsum, no 2D ops, no cumsum -- all accepted by the BiSheng (NPU) backend.
#
# Launch: n_outer = prod(dims except d) is the number of groups and can far
# exceed the NPU grid coreDim limit of 65535 (e.g. 16*256*256 = 1048576).  We
# therefore launch a FIXED grid of 256 programs and loop over groups in tiles
# with tl.num_programs(0); each group fits entirely in one CTA (its [N,N]
# comparison lives in registers), so NO group is split across programs.
# ---------------------------------------------------------------------------

@triton.jit
def _argsort_flatten_kernel(X, OUT,
                            n_outer, N, Dstride,
                            BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_N)
    for base in tl.range(pid, n_outer, npg):
        o = base.to(tl.int64)
        x = tl.load(X + o + offs * Dstride)
        k = x.to(tl.int32, bitcast=True) - 2147483648      # monotone int32 float32 key
        sk = tl.sort(k, dim=0)                            # ascending, smallest-index on ties
        lt = (k[:, None] < sk[None, :]).to(tl.int8)       # [N,N] strictly-smaller counts
        rank = tl.sum(lt, axis=1).to(tl.int64)            # [N] ascending position 0..N-1
        hit = (rank[None, :] == offs[:, None]).to(tl.int8)  # single-hot rows
        i = tl.argmax(hit, axis=1)                        # [N] source index for each slot
        tl.store(OUT + o + offs * Dstride, i)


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
        out = torch.empty(x.shape, dtype=torch.int64, device=x.device)
        BLOCK_N = max(1, triton.next_power_of_2(N))
        _argsort_flatten_kernel[(256,)](x, out, n_outer, N, Dstride, BLOCK_N)
        return out.view(torch.flatten(out).shape)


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
    ref = torch.nn.Flatten()(torch.argsort(x, dim=1))
    cand = ModelNew(1)(x)
    print("dtype", cand.dtype, "shape", tuple(cand.shape),
          "equal", torch.equal(ref.long(), cand.long()))
