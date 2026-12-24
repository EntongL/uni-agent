import torch
import triton
import triton.language as tl


@triton.jit
def _isinf_masked_fill_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel
    x = tl.load(x_ptr + offsets, mask=mask)
    is_posinf = x == float("inf")
    is_neginf = x == float("-inf")
    is_inf = is_posinf | is_neginf
    res = tl.where(is_inf, 0.0, x)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _isinf_masked_fill_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
