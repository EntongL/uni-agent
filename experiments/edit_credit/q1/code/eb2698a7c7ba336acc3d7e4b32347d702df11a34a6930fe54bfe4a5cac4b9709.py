import torch
import triton
import triton.language as tl


@triton.jit
def _logical_or_fmod_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0)
    y = tl.load(y_ptr + offs, mask=mask, other=0)
    res = tl.logical_or(x != 0, y != 0)
    val = tl.where(res, 1.0, 0.0)
    out = val % 2.0
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_shape):
        super().__init__()
        self.in_shape = in_shape

    def forward(self, x, y):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n = x.numel()
        BLOCK = 256
        grid = ((n + BLOCK - 1) // BLOCK,)
        _logical_or_fmod_kernel[grid](x, y, out, n, BLOCK=BLOCK)
        return out
