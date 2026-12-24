import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_tan_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, N, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        y = tl.exp(x) - 1.0
        z = tl.sin(y) / tl.cos(y)
        tl.store(Out + idx, z, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (256,)
        _expm1_tan_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
