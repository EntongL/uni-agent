import torch
import triton
import triton.language as tl


@triton.jit
def _stack_add_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    x_shape0, x_shape1, x_shape2,
    t1_shape0, t1_shape1, t1_shape2,
    t2_shape0, t2_shape1, t2_shape2,
    out_shape1, out_shape2,
    dim,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    total = (x_shape0 + t1_shape0 + t2_shape0) * out_shape1 * out_shape2
    offs = pid * BLOCK
    while offs < total:
        idx = offs + tl.arange(0, BLOCK)
        mask = idx < total
        i = idx // (out_shape1 * out_shape2)
        j = (idx // out_shape2) % out_shape1
        k = idx % out_shape2

        # dim is a scalar runtime int; tl.where on scalars is uniform.
        is0 = dim == 0
        is1 = dim == 1
        is2 = dim == 2

        sx0 = tl.where(is0, x_shape1 * x_shape2,
                       tl.where(is1, x_shape2, 1))
        sx1 = tl.where(is0, x_shape2,
                       tl.where(is1, 1, x_shape1))
        sx2 = tl.where(is0, 1,
                       tl.where(is1, x_shape1, 1))
        mx = tl.where(is0, x_shape0,
                      tl.where(is1, x_shape1, x_shape2))

        s10 = tl.where(is0, t1_shape1 * t1_shape2,
                       tl.where(is1, t1_shape2, 1))
        s11 = tl.where(is0, t1_shape2,
                       tl.where(is1, 1, t1_shape1))
        s12 = tl.where(is0, 1,
                       tl.where(is1, t1_shape1, 1))
        m1 = tl.where(is0, t1_shape0,
                      tl.where(is1, t1_shape1, t1_shape2))

        s20 = tl.where(is0, t2_shape1 * t2_shape2,
                       tl.where(is1, t2_shape2, 1))
        s21 = tl.where(is0, t2_shape2,
                       tl.where(is1, 1, t2_shape1))
        s22 = tl.where(is0, 1,
                       tl.where(is1, t2_shape1, 1))
        m2 = tl.where(is0, t2_shape0,
                      tl.where(is1, t2_shape1, t2_shape2))

        # output coordinate (i,j,k) expressed in each source's frame
        ci = tl.where(is0, i % x_shape0,
                      tl.where(is1, i, i * x_shape0))
        cj = tl.where(is0, j,
                      tl.where(is1, j % x_shape1, j * x_shape1))
        ck = tl.where(is0, k,
                      tl.where(is1, k, k % x_shape2))
        x_idx = ci * sx0 + cj * sx1 + ck * sx2

        ci = tl.where(is0, i % t1_shape0,
                      tl.where(is1, i, i * t1_shape0))
        cj = tl.where(is0, j,
                      tl.where(is1, j % t1_shape1, j * t1_shape1))
        ck = tl.where(is0, k,
                      tl.where(is1, k, k % t1_shape2))
        t1_idx = ci * s10 + cj * s11 + ck * s12

        ci = tl.where(is0, i % t2_shape0,
                      tl.where(is1, i, i * t2_shape0))
        cj = tl.where(is0, j,
                      tl.where(is1, j % t2_shape1, j * t2_shape1))
        ck = tl.where(is0, k,
                      tl.where(is1, k, k % t2_shape2))
        t2_idx = ci * s20 + cj * s21 + ck * s22

        x = tl.load(x_ptr + x_idx, mask=mask)
        t1 = tl.load(t1_ptr + t1_idx, mask=mask)
        t2 = tl.load(t2_ptr + t2_idx, mask=mask)
        out = tl.where(i % 3 == 0, x, tl.where(i % 3 == 1, t1, t2))
        tl.store(out_ptr + idx, out + 1, mask=mask)
        offs += nprogs * BLOCK


class ModelNew(torch.nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape, dim):
        super().__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = torch.nn.Parameter(torch.randn(tensor2_shape))
        self.dim = dim

    def forward(self, x):
        t1 = self.tensor1
        t2 = self.tensor2
        dim = self.dim
        s0, s1, s2 = x.shape
        out = torch.empty((s0 + t1.shape[0] + t2.shape[0], s1, s2),
                          device=x.device, dtype=x.dtype)
        BLOCK = 256
        grid = (256,)
        _stack_add_kernel[grid](
            x, t1, t2, out,
            s0, s1, s2,
            t1.shape[0], t1.shape[1], t1.shape[2],
            t2.shape[0], t2.shape[1], t2.shape[2],
            out.shape[1], out.shape[2],
            dim,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
