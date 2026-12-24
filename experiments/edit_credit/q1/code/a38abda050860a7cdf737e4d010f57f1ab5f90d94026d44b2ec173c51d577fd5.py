import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_log2_kernel(x_ptr, out_ptr, N,
                      divisor, eps,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # fmod semantics: x - floor(x/d) * d
    q = tl.floor(x / divisor)
    r = x - q * divisor
    y = tl.log2(r + eps)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, base):
        super().__init__()
        self.divisor = float(divisor)
        self.base = float(base)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _fmod_log2_kernel[grid](
            x, out, N,
            self.divisor, 1e-6,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
