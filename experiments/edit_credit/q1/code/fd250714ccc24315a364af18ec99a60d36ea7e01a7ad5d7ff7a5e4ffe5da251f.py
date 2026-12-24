import torch
import triton
import triton.language as tl


@triton.jit
def _nonzero_multiply_zeros_like_kernel(X, Y, numel, MULT,
                                        BLOCK_SIZE: tl.constexpr, MAX_ITERS: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    base = pid
    while base < numel:
        offs = base + tl.arange(0, BLOCK_SIZE)
        m = offs < numel
        v = tl.load(X + offs, mask=m)
        nz = (v != 0) & m
        # selected positions take x*mult; the zeros_like base is 0 everywhere else.
        out = tl.where(nz, v * MULT, 0.0)
        tl.store(Y + offs, out, mask=m)
        base += nprog


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier: float):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numel = int(x.numel())
        dev = x.device
        f32 = torch.float32
        y = x.to(f32)
        if numel == 0:
            return y.view_as(x)

        BS = 128
        MAX_ITERS = 128
        nprog = min(256, (numel + BS - 1) // BS)
        if nprog < 1:
            nprog = 1

        _nonzero_multiply_zeros_like_kernel[(nprog,)](
            y, y, numel, self.multiplier,
            BLOCK_SIZE=BS, MAX_ITERS=MAX_ITERS,
        )
        return y.view_as(x)
