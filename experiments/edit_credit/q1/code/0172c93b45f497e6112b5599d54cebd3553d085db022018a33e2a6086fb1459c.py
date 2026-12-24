import torch
import triton
import triton.language as tl


@triton.jit
def _ge_isneginf_kernel(x_ptr, out_ptr, n, scalar, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    ge = x >= scalar
    ge_val = ge.to(tl.float32)
    isneg = (ge_val == float('-inf')).to(tl.int8)
    tl.store(out_ptr + offs, isneg, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        BLOCK = 128
        grid = ((n + BLOCK - 1) // BLOCK,)
        _ge_isneginf_kernel[grid](x, out, n, self.scalar, BLOCK=BLOCK)
        return out
