import torch
import triton
import triton.language as tl


@triton.jit
def _cos_pow_kernel(X, OUT, power, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    c = tl.cos(x)
    y = tl.exp(power * tl.log(c))
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power: float):
        super().__init__()
        self.power = float(power)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _cos_pow_kernel[grid](x, out, self.power, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
