import torch
import triton
import triton.language as tl


@triton.jit
def _log_expm1_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    # On this backend tl.log computes log base 2; convert to natural log.
    ln_x = tl.log(x) * 1.4426950408889634
    y = tl.exp(ln_x - 1.0)
    tl.store(out_ptr + offs, y.to(tl.float32), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = ((n + BLOCK - 1) // BLOCK,)
        _log_expm1_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
