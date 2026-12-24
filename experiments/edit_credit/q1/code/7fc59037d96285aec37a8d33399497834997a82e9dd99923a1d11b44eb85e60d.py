import torch
import triton
import triton.language as tl


@triton.jit
def _multiply_zeros_like_kernel(X, Y, numel, MULT, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    base = pid
    while base < numel:
        offs = base + tl.arange(0, BLOCK_SIZE)
        m = offs < numel
        v = tl.load(X + offs, mask=m)
        out = v * MULT
        tl.store(Y + offs, out, mask=m)
        base += nprog


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier: float):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numel = int(x.numel())
        dev = x.device
        if numel == 0:
            return torch.empty_like(x)
        x = x.contiguous()
        y = torch.empty_like(x)
        BS = 256
        nprog = min(256, (numel + BS - 1) // BS)
        if nprog < 1:
            nprog = 1
        _multiply_zeros_like_kernel[(nprog,)](
            x, y, numel, self.multiplier, BLOCK_SIZE=BS,
        )
        return y
