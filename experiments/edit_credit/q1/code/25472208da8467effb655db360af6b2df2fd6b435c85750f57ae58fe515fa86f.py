import torch
import triton
import triton.language as tl


@triton.jit
def _ge_isneginf_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    # x is float; ge with scalar produces bool; isneginf of bool is always False
    result = (x >= 0.0).to(tl.float32)  # intermediate bool as float
    out = (result == float('-inf'))  # never true
    tl.store(out_ptr + offs, out.to(tl.int8), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _ge_isneginf_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
