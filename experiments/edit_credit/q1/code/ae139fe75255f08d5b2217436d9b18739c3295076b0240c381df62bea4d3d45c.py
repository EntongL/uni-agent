import math
import torch
import triton
import triton.language as tl


# Vectorized in-register bitonic sort of a 1D fp tensor of length N=2**LOGN, ascending.
# All per-stage SHAPE dims are built from pure Python ints (LOGN, _ks, _js) via bit
# shifts, because arithmetic on the tl.constexpr param N yields a constexpr *tensor*
# that Triton rejects as a shape element. N (constexpr) is used only for arange and the
# final (N,) reshape, which accept the param directly.
@triton.jit
def _bitonic_asc(X, N: tl.constexpr, LOGN: tl.constexpr):
    for _ks in tl.static_range(1, LOGN + 1):
        klog = _ks                      # k = 2**klog   (python int)
        for _js in tl.static_range(_ks - 1, -1, -1):
            jlog = _js                  # j = 2**jlog   (python int)
            j = 1 << jlog               # python int
            Glog = LOGN - 1 - jlog      # G = N // (2*j) = 2**(LOGN-1-jlog)
            G = 1 << Glog               # python int
            # A[g,h,t] flat = g*2j + h*j + t ; compare-exchange (g,0,t) with (g,1,t)
            A = tl.reshape(X, (G, 2, j))
            B = tl.permute(A, (0, 2, 1))  # B[g,t,h] = A[g,h,t]
            a, b = tl.split(B)            # a[g,t]=A[g,0,t]; b[g,t]=A[g,1,t]
            grp = tl.arange(0, G)
            # k-block index of group g: g // (k // (2*j)) = g // 2**(klog - jlog - 1)
            kperlog = klog - jlog - 1
            kper = 1 << kperlog
            kblk = grp // kper
            up = (kblk % 2) == 0         # True -> ascending merge, False -> descending
            up_b = tl.reshape(up, (G, 1))
            a_new = tl.where(up_b, tl.minimum(a, b), tl.maximum(a, b))
            b_new = tl.where(up_b, tl.maximum(a, b), tl.minimum(a, b))
            C = tl.join(a_new, b_new)     # C[g,t,0]=a_new, C[g,t,1]=b_new  (G,j,2)
            D = tl.permute(C, (0, 2, 1))  # D[g,h,t]  (G,2,j)
            X = tl.reshape(D, (N,))
    return X


@triton.jit
def _sort_rows_kernel(X_ptr, OUT_ptr, M, N: tl.constexpr, LOGN: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    base = X_ptr + row * N
    vals = tl.load(base + offs)
    svals = _bitonic_asc(vals, N, LOGN)
    obase = OUT_ptr + row * N
    tl.store(obase + offs, svals)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, weight_shape):
        super(ModelNew, self).__init__()
        self.weight = torch.nn.Parameter(torch.randn(*weight_shape))
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        M = shape[0]
        N = shape[1]
        LOGN = int(round(math.log2(N)))
        out = torch.empty_like(x)
        _sort_rows_kernel[(M,)](x, out, M, N=N, LOGN=LOGN)
        return out
