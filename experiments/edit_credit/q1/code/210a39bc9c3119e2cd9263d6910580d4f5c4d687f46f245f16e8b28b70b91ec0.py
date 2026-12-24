import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_view_as_real_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for tile in range(pid, n_elements, num_progs):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        # x viewed as float32: real at 2*offs, imag at 2*offs+1
        real = tl.load(x_ptr + 2 * offs, mask=mask, other=0.0)
        imag = tl.load(x_ptr + 2 * offs + 1, mask=mask, other=0.0)
        # square of complex: (a+bi)^2 = (a^2 - b^2) + (2ab)i
        sq_real = real * real - imag * imag
        sq_imag = 2.0 * real * imag
        # output is float32 with shape (..., 2): real at 2*offs, imag at 2*offs+1
        tl.store(out_ptr + 2 * offs, sq_real, mask=mask)
        tl.store(out_ptr + 2 * offs + 1, sq_imag, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape + (2,), dtype=torch.float32, device=x.device)
        n_elements = x.numel()
        x_view = x.view(torch.float32)
        BLOCK = 1024
        grid = (256,)
        _square_view_as_real_kernel[grid](x_view, out, n_elements, BLOCK=BLOCK)
        return out
