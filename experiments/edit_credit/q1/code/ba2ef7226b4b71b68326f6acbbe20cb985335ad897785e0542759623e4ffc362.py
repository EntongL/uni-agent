import torch
import triton
import triton.language as tl


@triton.jit
def _sin_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = n_elements
    # grid-stride loop over tiles
    while pid * BLOCK < total:
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.sin(x)
        tl.store(out_ptr + offs, y, mask=mask)
        pid += num_progs


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _sin_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
