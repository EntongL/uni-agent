import torch
import triton
import triton.language as tl


@triton.jit
def _acos_maximum_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    # total work = N elements, split across `num` programs
    per_prog = tl.cdiv(N, num)
    start = pid * per_prog
    end = tl.minimum(start + per_prog, N)
    for off in range(start, end, BLOCK_SIZE):
        offs = off + tl.arange(0, BLOCK_SIZE)
        mask = offs < end
        x = tl.load(x_ptr + offs, mask=mask)
        # acos(x) = 2 * atan2(sqrt(1 - x^2), 1 + x), valid and accurate on [-1, 1]
        one = 1.0
        s = tl.sqrt((one - x) * (one + x))
        y = tl.maximum(2.0 * tl.atan2(s, one + x), 0.0)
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
