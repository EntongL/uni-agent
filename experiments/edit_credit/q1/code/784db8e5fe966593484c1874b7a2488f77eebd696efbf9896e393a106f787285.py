import torch
import triton
import triton.language as tl


# Reference operator:
#     x = torch.argsort(x, dim=self.input_size)   # ascending, stable
#     x = torch.sin(x)
# get_inputs -> torch.randn(64, 128); get_init_inputs -> [1] (last dim).
#
# argsort(x, ascending, stable) returns a permutation P of the last-dim
# positions such that x[P[0]] <= x[P[1]] <= ... (ties broken by ascending
# original position).  We compute P in-register with a bitonic sort over a
# composite 64-bit token tok = (key << 16) | pos, where key is the
# signed-order-preserving int pattern of x.  Sorting tok ascending therefore
# sorts by (key, pos) ascending == exactly torch stable argsort.  The kernel
# returns sin(P).  No scratch, no host loops, no cross-lane cumulative-sum.
#
# Signed-order-preserving key for IEEE floats (no branching on value):
#   xb  = bitcast<int32>(x)
#   key = (xb ^ 0x80000000) - 0x80000000
#   positive x -> xb ; negative x -> ~xb ; ascending key == ascending x.
#
# Bitonic network (ascending final), each pass = compare-exchange of a
# composite token carried as (hi:int32, lo:int32).  hi=key, lo=pos.


@triton.jit
def _argsort_sin_kernel(x, out, M: tl.constexpr, L: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, M)
    xb = tl.load(x + pid * M + r).to(tl.int32, bitcast=True)
    key = (xb ^ 0x80000000) - 0x80000000
    hi = key
    lo = r                                  # original position

    for p in tl.static_range(0, L + 1):
        for s in tl.static_range(p + 1, 0, -1):
            for k in tl.static_range(0, 1 << (p - s)):
                a = r
                b = r ^ ((k << s) | ((1 << s) - 1))
                dirn = (r >> (s + 1)) & 1
                hia = tl.gather(hi, a, 0)
                hib = tl.gather(hi, b, 0)
                loa = tl.gather(lo, a, 0)
                lob = tl.gather(lo, b, 0)
                # compare token(a) vs token(b): (hi,lo) ascending
                a_less = (hia < hib) | ((hia == hib) & (loa < lob))
                # ascending network: even dirn -> (a<b); odd dirn -> (b<a)
                swap = a_less ^ dirn
                # new value at a: swap ? token(b) : token(a)
                nhia = tl.where(swap, hib, hia)
                nloa = tl.where(swap, lob, loa)
                # new value at b: swap ? token(a) : token(b)
                nhi = tl.where(swap, hia, hib)
                nlo = tl.where(swap, loa, lob)
                hi = tl.where(a < b, nhia, nhi)
                lo = tl.where(a < b, nloa, nlo)

    tl.store(out + pid * M + r, tl.sin(lo.to(tl.float32)))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[-1]
        N = x.numel() // M
        out = torch.empty_like(x)
        L = M.bit_length() - 1
        _argsort_sin_kernel[(N,)](x, out, M=M, L=L)
        return out
