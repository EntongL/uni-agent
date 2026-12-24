import torch
import triton
import triton.language as tl


@triton.jit
def _min_clone_kernel(x_ptr, min_out_ptr, clone_out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(clone_out_ptr + offs, x, mask=mask)
    if pid == 0:
        result = float('inf')
        for start in range(0, N, BLOCK):
            moffs = start + tl.arange(0, BLOCK)
            mmask = moffs < N
            mx = tl.load(x_ptr + moffs, mask=mmask, other=float('inf'))
            result = tl.minimum(result, tl.min(mx))
        tl.store(min_out_ptr, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        x_min = torch.empty((), dtype=x.dtype, device=x.device)
        x_clone = torch.empty_like(x)
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _min_clone_kernel[grid](x, x_min, x_clone, N, BLOCK=BLOCK)
        return x_min, x_clone
