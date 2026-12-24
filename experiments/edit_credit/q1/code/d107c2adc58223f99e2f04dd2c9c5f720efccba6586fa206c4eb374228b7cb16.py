import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(X, Out, DIVIDEND, DIVISOR, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = n_elements
    for base in range(pid * BLOCK, total, nprog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        x = tl.load(X + offs, mask=mask)
        d = tl.cast(DIVIDEND, x.dtype)
        quotient = tl.floor(x / d)
        result = (x - quotient * d) >= DIVISOR
        tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        grid = (1,)
        _fmod_ge_kernel[grid](x, out, self.dividend, self.divisor, n_elements, BLOCK=256)
        return out
