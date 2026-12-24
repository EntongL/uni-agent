import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(x_ptr, out_ptr, total_elements, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for tile in range(pid, total_elements, num_progs):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total_elements
        x_re = tl.load(x_ptr + 2 * offs, mask=mask, other=0.0)
        x_im = tl.load(x_ptr + 2 * offs + 1, mask=mask, other=0.0)
        ea = tl.exp(x_re)
        out_re = ea * tl.cos(x_im)
        out_im = ea * tl.sin(x_im)
        tl.store(out_ptr + 2 * offs, out_re, mask=mask)
        tl.store(out_ptr + 2 * offs + 1, out_im, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape + (2,), dtype=torch.float32, device=x.device)
        total = x.numel()
        BLOCK = 256
        grid = (256,)
        x_flat = x.view(torch.float32).view(-1)
        out_flat = out.view(-1)
        _exp_view_as_real_kernel[grid](x_flat, out_flat, total, BLOCK=BLOCK)
        return out
