import torch
import triton
import triton.language as tl


@triton.jit
def _abs_deg2rad_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.abs(x)
    # deg2rad: x * pi / 180
    result = x * (3.141592653589793 / 180.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 256
        grid = ((N + BLOCK - 1) // BLOCK,)
        _abs_deg2rad_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
