import torch
import triton
import triton.language as tl


@triton.jit
def _log2_fmod2_kernel(X, OUT, BLOCK_SIZE: tl.constexpr):
    # fmod(2*log2(x), 2) == 2 * fmod(log2(x), 2); emit the final value directly.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    l = tl.log2(x)
    r = l - tl.floor(l) * 2.0
    r = tl.where(l < 0.0, -r, r)
    tl.store(OUT + offs, r * 2.0)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.numel()
        if n == 0:
            return x.new_empty(x.shape)
        xc = x.contiguous()
        out = torch.empty_like(xc)
        B = 1024
        _log2_fmod2_kernel[(triton.cdiv(n, B),)](xc, out, B)
        return out.view_as(x)
