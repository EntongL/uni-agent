import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, y_ptr, dim_b, dim_c, dim_d, NUM_PROG,
                     BLOCK_B: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    dim_a = 64
    total_tiles = dim_a * dim_c
    for tile in range(pid, total_tiles, NUM_PROG):
        a = tile // dim_c
        c = tile % dim_c
        # x[a, b, c, d]: linear = a*(dim_b*dim_c*dim_d) + b*(dim_c*dim_d) + c*dim_d + d
        xb = a * (dim_b * dim_c * dim_d) + c * dim_d
        cd = dim_c * dim_d
        yb = a * (dim_c * dim_d) + c * dim_d
        for d0 in range(0, dim_d, BLOCK_D):
            d_off = d0 + tl.arange(0, BLOCK_D)
            mval = tl.zeros([BLOCK_D], dtype=x_ptr.dtype.element_ty) - 3.4e38
            for b0 in range(0, dim_b, BLOCK_B):
                b_off = b0 + tl.arange(0, BLOCK_B)
                vals = tl.load(x_ptr + xb + (b_off[:, None]) * cd + d_off[None, :])
                mval = tl.maximum(mval, tl.max(vals, 0))
            res = tl.math.log2(mval)
            tl.store(y_ptr + yb + d_off, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], 1, x.shape[2], x.shape[3], dtype=x.dtype, device=x.device)
        grid = (256,)
        _max_log2_kernel[grid](x, out, x.shape[1], x.shape[2], x.shape[3], 256,
                               BLOCK_B=32, BLOCK_D=256)
        return out
