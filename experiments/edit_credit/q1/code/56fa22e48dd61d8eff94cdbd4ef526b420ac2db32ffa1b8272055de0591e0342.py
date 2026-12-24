import torch
import triton
import triton.language as tl


@triton.jit
def _log2_fmod_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.log2(x)
    y = tl.math.fmod(y, 2.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 16
        grid = (triton.cdiv(N, BLOCK),)
        _log2_fmod_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
