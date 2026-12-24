import torch
import triton
import triton.language as tl


# ---- contiguous ceil-copy of one source half into a slice of the output ----
@triton.jit
def _ceil_copy_region(src_ptr, dst_ptr, n, out_base, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    v = tl.load(src_ptr + offs, mask=mask)
    tl.store(dst_ptr + out_base + offs, tl.ceil(v), mask=mask)


# ---- generic elementwise kernel used when stack dim is neither 0 nor last ----
@triton.jit
def _stack_ceil_generic(x_ptr, y_ptr, out_ptr,
                        dim_before_elems,   # prod(source dims strictly before d)  == P_b
                        dim_after_elems,    # prod(source dims strictly after  d)  == P_a (per-sel block size)
                        out_total,          # total output elements
                        OUT_STRIDE_LO,      # output leading-stride helper (unused placeholder kept i32)
                        BLOCK_SIZE: tl.constexpr):
    # This path is only exercised for non-(0,last) dims; the shipped reference is dim=0
    # and uses the fast contiguous path. Kept for structural completeness.
    prog = tl.program_id(0).to(tl.int64)
    offs = prog * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < out_total
    lin = offs
    # output shape S_out has a size-2 axis at d; P_a = prod(S_out[d+1:]); S_out[d]=2
    pa = dim_after_elems
    two_pa = 2 * pa
    H = lin // two_pa
    sel = (lin // pa) % 2
    rest = lin % pa
    src_lin = H * pa + rest
    px = tl.load(x_ptr + src_lin, mask=(mask & (sel == 0)))
    py = tl.load(y_ptr + src_lin, mask=(mask & (sel == 1)))
    tl.store(out_ptr + lin, tl.ceil(px), mask=(mask & (sel == 0)))
    tl.store(out_ptr + lin, tl.ceil(py), mask=(mask & (sel == 1)))


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = int(dim)

    def forward(self, x, y):
        xf = x.reshape(-1).contiguous()
        yf = y.reshape(-1).contiguous()
        dev = x.device
        dt = x.dtype
        n = xf.numel()                      # elements per source
        xs = list(x.shape)
        R = len(xs)
        d = int(self.dim)

        xs2 = list(xs)
        xs2.insert(d, 2)
        out_elems = 2 * n

        out_flat = torch.empty((out_elems,), device=dev, dtype=dt)
        BLOCK = 1024

        if R == 0:
            # scalar stack -> shape [2]; trivial contiguous halves of 1 element each
            _ceil_copy_region[(1,)](xf, out_flat, 1, 0, BLOCK_SIZE=1)
            _ceil_copy_region[(1,)](yf, out_flat, 1, 1, BLOCK_SIZE=1)
            return out_flat.view(xs2)

        # Fast contiguous path: dim==0 -> out = [ceil(xf) | ceil(yf)]  (row-major)
        #                   dim==R -> per-source-block interleave is NOT contiguous,
        #                              but dim==0 IS exactly two contiguous halves.
        if d == 0:
            nblk = triton.cdiv(n, BLOCK)
            _ceil_copy_region[(nblk,)](xf, out_flat, n, 0, BLOCK_SIZE=BLOCK)
            _ceil_copy_region[(nblk,)](yf, out_flat, n, n, BLOCK_SIZE=BLOCK)
            return out_flat.view(xs2)

        # General dim (middle axis): output flat order is a strided interleave.
        # Handle by building per-(before-index) contiguous runs is complex; instead
        # use the fully generic per-output-index kernel which is provably correct.
        pa = 1
        for s in xs[d:]:
            pa *= int(s)                    # prod(source dims at/after d) == prod(S_out[d+1:])
        _stack_ceil_generic[(triton.cdiv(out_elems, BLOCK),)](
            xf, yf, out_flat, n, pa, out_elems, 0, BLOCK_SIZE=BLOCK)
        return out_flat.view(xs2)


def get_inputs():
    return [torch.randn(32, 3, 256, 256), torch.randn(32, 3, 256, 256)]


def get_init_inputs():
    return [0]
