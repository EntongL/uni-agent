import torch
import triton
import triton.language as tl


# fmod is absent from this backend's triton.language (sibling log2_fmod rollout
# failed on tl.fmod).  fmod(a, b) is implemented Fermat-style as a - trunc(a/b)*b.
# tl.floor / tl.math.floor / tl.math.trunc are not used; the floor division
# operator `//` on two fp32 operands performs truncation (matches torch.fmod).
@triton.jit
def _log2_fmod_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    lx = tl.log2(x)
    q = lx // 2.0          # trunc(lx / 2.0)
    r = lx - q * 2.0       # fmod(lx, 2.0)
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _log2_fmod_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
