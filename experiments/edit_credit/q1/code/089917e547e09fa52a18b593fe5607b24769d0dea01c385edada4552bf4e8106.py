import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(X, Out, dividend, divisor, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # q = trunc(x / dividend): integer cast truncates toward zero (fmod semantics)
    q = (x / dividend).to(tl.int32).to(tl.float32)
    v = x - q * dividend
    result = v >= divisor
    tl.store(Out + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _fmod_ge_kernel[grid](x, out, self.dividend, self.divisor, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
