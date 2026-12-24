import torch
import triton
import triton.language as tl


@triton.jit
def _logical_or_fmod_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0).to(tl.int32)
    y = tl.load(y_ptr + offs, mask=mask, other=0).to(tl.int32)
    logical_or = (x != 0) | (y != 0)
    # fmod of a bool (0/1) by 2.0 is the identity; keep result as 0/1
    result = tl.where(logical_or, 1, 0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_shape):
        super().__init__()
        self.in_shape = in_shape

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _logical_or_fmod_kernel[grid](x, y, out, n, BLOCK=BLOCK)
        return out
