import torch
import triton
import triton.language as tl


@triton.jit
def _cos_neg_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for offset in range(pid * BLOCK, n, npg * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n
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
        grid = (256,)
        _cos_neg_kernel[grid](x, out, n, BLOCK=1024)
        return out
