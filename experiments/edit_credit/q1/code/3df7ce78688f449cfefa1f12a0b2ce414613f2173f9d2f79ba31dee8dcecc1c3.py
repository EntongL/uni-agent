import torch
import triton
import triton.language as tl


@triton.jit
def _exp_sinc_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    e = tl.exp(x)
    # torch.sinc(x) = sin(pi * x) / (pi * x), with sinc(0) = 1
    y = tl.sin(tl.constexpr(3.141592653589793) * e) / (tl.constexpr(3.141592653589793) * e)
    y = tl.where(e == 0, 1.0, y)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(N, BLOCK),)
        _exp_sinc_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
