import torch
import triton
import triton.language as tl


@triton.jit
def _min_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    result = float('inf')
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
        result = tl.minimum(result, tl.min(x))
    tl.store(out_ptr, result)


@triton.jit
def _clone_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        x_min = torch.empty((), dtype=x.dtype, device=x.device)
        x_clone = torch.empty_like(x)
        _min_kernel[(1,)](x, x_min, N, BLOCK=1024)
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _clone_kernel[grid](x, x_clone, N, BLOCK=BLOCK)
        return x_min, x_clone
