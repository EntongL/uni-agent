import torch
import triton
import triton.language as tl


@triton.jit
def _ge_isneginf_kernel(x_ptr, out_ptr, numel, scalar, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, numel, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < numel
        x = tl.load(x_ptr + idx, mask=mask)
        ge = tl.where(x >= scalar, 1.0, 0.0)
        isneg = tl.where(ge < 0, 1, 0)
        tl.store(out_ptr + idx, isneg.to(tl.int8), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        numel = x.numel()
        out = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        BLOCK = 256
        grid = (256,)
        _ge_isneginf_kernel[grid](x, out, numel, self.scalar, BLOCK=BLOCK)
        return out
