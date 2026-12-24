import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_tan_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for off in range(pid * BLOCK, N, num * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(x_ptr + idx, mask=mask)
        e = tl.exp(x) - 1.0
        y = tl.sin(e) / tl.cos(e)
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 256
        grid = (256,)
        _expm1_tan_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
