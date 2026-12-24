import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, y_ptr, dim_b, NUM_PROG):
    # x: [64, dim_b, 512, 1024], y: [64, 1, 512, 1024]
    # output flat index i: a = i // 524288, cd = i % 524288
    # x[a, b, cd] = x[a*dim_b*524288 + b*524288 + cd]
    pid = tl.program_id(0)
    total_out = 64 * 512 * 1024  # 33554432
    BLOCK: tl.constexpr = 4096
    for base in range(pid * BLOCK, total_out, NUM_PROG * BLOCK):
        i = base + tl.arange(0, BLOCK)
        a = i // 524288
        cd = i % 524288
        # for each element, load dim_b values and take max
        # x[a, b, cd] at x_ptr + a * dim_b * 524288 + b * 524288 + cd
        mval = tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty) - 3.4e38
        for b in range(0, dim_b):
            vals = tl.load(x_ptr + a * (dim_b * 524288) + b * 524288 + cd)
            mval = tl.maximum(mval, vals)
        res = tl.log(mval) * (1.0 / 0.6931471805599453)
        tl.store(y_ptr + i, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], 1, x.shape[2], x.shape[3], dtype=x.dtype, device=x.device)
        grid = (256,)
        _max_log2_kernel[grid](x, out, x.shape[1], 256)
        return out
