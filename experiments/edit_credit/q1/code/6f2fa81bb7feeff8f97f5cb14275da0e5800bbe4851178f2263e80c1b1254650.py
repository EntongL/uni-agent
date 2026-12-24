import torch
import triton
import triton.language as tl


@triton.jit
def _ge_mul_kernel(x_ptr, aux_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    # aux_ptr[0] = threshold, aux_ptr[1] = multiplier
    threshold = tl.load(aux_ptr)
    multiplier = tl.load(aux_ptr + 1)

    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    result = tl.where(x >= threshold, multiplier, 0.0)
    tl.store(out_ptr + offs, result)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold, multiplier):
        super(ModelNew, self).__init__()
        self.threshold = threshold
        self.multiplier = multiplier

    def forward(self, x):
        out = torch.empty_like(x)
        aux = torch.tensor([self.threshold, self.multiplier], device=x.device, dtype=x.dtype)
        n = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _ge_mul_kernel[grid](x, aux, out, BLOCK_SIZE=BLOCK_SIZE)
        return out
