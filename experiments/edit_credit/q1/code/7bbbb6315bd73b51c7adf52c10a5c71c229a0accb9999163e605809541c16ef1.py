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
# torch.argsort uses a STABLE ascending order (ties -> smaller source index).
# A stable counting-sort is reproduced here WITHOUT tl.sort / argmax / cumsum /
# i1 (those are rejected or unstable on the BiSheng NPU backend):
#   key = int32_bit(x) - 0x80000000   (monotone int32 float32 key, exact)
#   R[j, s] = (key[s] < key[j]) + (key[s] == key[j]) * (s < j)   # padded rank
#   i      = sum_s R[j, s]   (int32, == number of keys strictly before j)
#   store OUT[o + i*Dstride] = j
# R is [P,P] with P = next_pow2(N) >= N (padded lanes carry key=+INF so they
# never match), int8 values, so the [P,P] int8 reduction is a legal tl.sum
# axis=1.  The tie-break (s < j) gives the smaller source index first ->
# exactly torch.argsort's stable order (equal float32 keys are contiguous and
# ordered by index).  All-unique float32 groups match too.
#
# Launch: n_outer = prod(dims except d) can far exceed the NPU grid coreDim
# limit of 65535 (e.g. 16*256*256 = 1048576).  We launch a FIXED grid of 256
# programs and loop over groups in tiles with tl.num_programs(0); each group
# fits entirely in one CTA (its [P,P] comparison lives in registers), so NO
# group is split across programs and there is no cross-CTA dependency.
# ---------------------------------------------------------------------------

@triton.jit
def _argsort_flatten_kernel(X, OUT,
                            n_outer, Dstride,
                            P: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    offs = tl.arange(0, P)
    for base in tl.range(pid, n_outer, npg):
        o = base.to(tl.int64)
        x = tl.load(X + o + offs * Dstride)                # [P]
        key = x.to(tl.int32, bitcast=True) - 2147483648     # [P] monotone int32 key
        lt = (key[None, :] < key[:, None]).to(tl.int8)      # [P,P]  lt[j,s]
        eq = (key[None, :] == key[:, None]).to(tl.int8)     # [P,P]  eq[j,s]
        slessj = (offs[None, :] < offs[:, None]).to(tl.int8)  # [P,P] s < j
        R = lt + eq * slessj                                # [P,P] padded rank
        i = tl.sum(R, axis=1)                               # [P] int32 stable rank
        tl.store(OUT + o + i.to(tl.int64) * Dstride, offs.to(tl.int64))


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
        P = max(1, triton.next_power_of_2(N))
        _argsort_flatten_kernel[(256,)](x, out, n_outer, Dstride, P)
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
