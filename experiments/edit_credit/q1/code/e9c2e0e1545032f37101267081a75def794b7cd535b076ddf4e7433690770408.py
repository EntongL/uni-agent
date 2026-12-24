import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_kernel(X, Out, n_elem, ratio, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(X + offs, mask=mask, other=float('inf'))
    m = tl.min(x)
    rad = m * (3.141592653589793 / 180.0)
    val = rad / ratio
    if pid == 0:
        tl.store(Out, val)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super(ModelNew, self).__init__()
        self.reduction_ratio = reduction_ratio
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        n_elem = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        out = torch.empty((), dtype=x.dtype, device=x.device)
        _min_deg2rad_kernel[grid](x, out, n_elem, self.reduction_ratio, BLOCK_SIZE=BLOCK_SIZE)
        return out
