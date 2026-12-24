import torch
import triton
import triton.language as tl


@triton.jit
def _stack_ceil_fused_kernel(
    x_ptr,          # source tensor x (flat row-major)
    y_ptr,          # source tensor y (flat row-major)
    out_ptr,        # output tensor (flat row-major), shape = stacked then ceiled
    total_out,      # total number of output elements
    pa,             # P_after = prod(output dims after stacked axis d)
    two_pa,         # 2 * P_after
    BLOCK_SIZE: tl.constexpr,
):
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_out

    lin = offs
    # decompose output linear index into sel (stacked axis value) and src_lin
    H = lin // two_pa
    sel = (lin // pa) % 2
    rest = lin % pa
    src_lin = H * pa + rest

    xv = tl.load(x_ptr + src_lin, mask=(mask & (sel == 0)))
    yv = tl.load(y_ptr + src_lin, mask=(mask & (sel == 1)))
    val = tl.where(sel == 0, xv, yv)

    cv = tl.ceil(val)
    tl.store(out_ptr + lin, cv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        xf = x.reshape(-1)
        yf = y.reshape(-1)
        dev = x.device
        dt = x.dtype
        out_elems = xf.numel()
        src_elems = out_elems // 2

        # Output shape = stacked shape; total elements = 2 * src_elems.
        # Recompute src_elems from x to be safe (both inputs same numel).
        xs = list(x.shape)              # rank R
        d = int(self.dim) % (len(xs) + 1) if len(xs) > 0 else 0
        # output shape S_out: insert a 2 at axis d of xs
        # P_after = prod of output dims strictly after axis d
        #   = prod(xs[d:])           (dims after the inserted axis are xs[d..])
        after_shape = xs[d:]
        pa = 1
        for s in after_shape:
            pa *= int(s)
        two_pa = 2 * pa

        out = torch.empty((2 * xf.numel(),), device=dev, dtype=dt)

        total_out = out_elems
        BLOCK_SIZE = 1024
        nprog = triton.cdiv(total_out, BLOCK_SIZE)
        _stack_ceil_fused_kernel[(nprog,)](
            xf, yf, out, total_out, pa, two_pa,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        # Reconstruct the stacked output shape so downstream indexing matches torch.stack.
        xs2 = list(xs)
        xs2.insert(d, 2)
        out = out.view(xs2)
        return out


def get_inputs():
    return [torch.randn(32, 3, 256, 256), torch.randn(32, 2, 256, 256).reshape(32, 3, 256, 256)]


def get_init_inputs():
    return [0]
