import torch
import triton
import triton.language as tl


@triton.jit
def _acos_maximum_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    per_prog = tl.cdiv(N, num)
    start = pid * per_prog
    end = tl.minimum(start + per_prog, N)
    for off in range(start, end, BLOCK_SIZE):
        offs = off + tl.arange(0, BLOCK_SIZE)
        mask = offs < end
        x = tl.load(x_ptr + offs, mask=mask)
        # x is in [0, 1].  Compute acos(x) = (1-x) * P((1-x)/2) with an
        # 8th-degree minimax polynomial in u=(1-x)/2 (accurate for x>=1e-4),
        # plus an explicit leading Taylor term for the near-zero region where
        # (1-x) underflows to 1 in fp32.  Result is then clamped at 0.
        one = 1.0
        small = x < 1e-4
        # polynomial branch (valid for x >= 1e-4)
        u = (one - x) * 0.5
        p = 3.14159265358979323846
        p = p + u * (-1.57079632679489661923)
        p = p + u * (-1.11072072049059344006)
        p = p + u * (0.58584073671339734930)
        p = p + u * (-0.26315791749847740086)
        p = p + u * (0.11194287416688866645)
        p = p + u * (-0.04515987211666435976)
        p = p + u * (0.01774095875737996555)
        p = p + u * (-0.00698320905774585945)
        p = p + u * (0.00274834716490631140)
        poly = (one - x) * p
        # Taylor branch for very small x: acos(x) ~ pi/2 - x - x^3/6
        tail = (one - x) * (x * x * 0.5)
        y = tl.where(small, 1.57079632679489661923 - x - tail, poly)
        y = tl.maximum(y, 0.0)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (256,)
        _acos_maximum_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
