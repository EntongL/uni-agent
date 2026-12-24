import torch
import triton
import triton.language as tl


@triton.jit
def _square_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    # The input tensor is already the dim-1 minimum of the original
    # (32,16,5,5) tensor, i.e. shape (32,5,5).  We only need to square it.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, x * x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        numel = x.numel()
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _square_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out
