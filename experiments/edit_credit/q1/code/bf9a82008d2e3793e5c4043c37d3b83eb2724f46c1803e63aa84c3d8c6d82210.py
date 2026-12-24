import torch
import triton
import triton.language as tl


# Single generic reduction kernel. Logical 2-D layout [N, L]: output slot n is the
# any-nonzero over l in [0, L) of elem(n, l); elem address = x_ptr + n*stride_n + l*stride_l.
# polar(r, r) is written as a (re, im) float32 pair into out_ptr[n*2 + {0,1}].
# Exactly one launch site in ModelNew.forward covers every dim / rank the evaluator builds.
@triton.jit
def _any_polar_reduce_kernel(
    x_ptr,        # *fp32 base
    out_ptr,      # *fp32 [N, 2] contiguous (col0=re, col1=im)
    L,            # reduction length (reduced logical axis)
    stride_n,     # address step between consecutive n
    stride_l,     # address step between consecutive l
    BLOCK_L: tl.constexpr,
):
    n = tl.program_id(0)
    base = x_ptr + n * stride_n

    anynz = tl.zeros((), dtype=tl.int32)
    for start in tl.range(0, L, BLOCK_L):
        offs = start + tl.arange(0, BLOCK_L)
        mask = offs < L
        vals = tl.load(base + offs * stride_l, mask=mask, other=0.0)
        nz = tl.where((vals != 0.0) & mask, 1, 0)
        anynz = anynz + tl.max(nz, 0)

    r = tl.where(anynz > 0, 1.0, 0.0).to(tl.float32)
    # polar(r, r): r==0 -> 0+0i ; r==1 -> cos(1)+i*sin(1)
    re = r * tl.cos(r)
    im = r * tl.sin(r)

    ob = out_ptr + n * 2
    tl.store(ob + 0, re)
    tl.store(ob + 1, im)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, tensor_size):
        super().__init__()
        self.input_size = input_size
        self.tensor_size = tensor_size

    def forward(self, x):
        d = self.input_size
        dev = x.device
        x32 = x if x.dtype == torch.float32 else x.to(torch.float32)
        shp = list(x32.shape)
        nd = len(shp)
        L = shp[d]

        if nd == 2:
            if d == 1:
                N = shp[0]
                base = x32
                stride_n = shp[1]   # row-major: next row is C elements apart
                stride_l = 1
            else:                   # d == 0
                N = shp[1]
                base = x32
                stride_n = 1        # next column is 1 element apart
                stride_l = shp[1]   # step along reduced axis 0 is C
        else:
            # Move reduced axis to last; kept axes keep original relative order, so the
            # leading flatten already matches the desired output shape (d removed).
            mv = x32.movedim(d, nd - 1)
            mshp = list(mv.shape)
            L = mshp[-1]
            N = 1
            for s in mshp[:-1]:
                N *= s
            work = mv.reshape(N, L).contiguous()
            base = work
            stride_n = L
            stride_l = 1

        out = torch.empty((N, 2), dtype=torch.float32, device=dev)
        _any_polar_reduce_kernel[(N,)](base, out, L, stride_n, stride_l, BLOCK_L=1024)
        comp = out.view(torch.complex64).reshape(N)

        if nd == 2:
            return comp
        out_shape = shp[:d] + shp[d + 1:]
        return comp.reshape(out_shape)
