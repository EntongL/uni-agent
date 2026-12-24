import torch
import triton
import triton.language as tl


@triton.jit
def _cos_neg_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        y = -tl.cos(x)
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        x = x.contiguous()
        out = out.contiguous()
        BLOCK = 1024
        grid = (256,)
        _cos_neg_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
