import torch
import triton
import triton.language as tl


@triton.jit
def _nz_mul_kernel(X, Out, total, multiplier,
                   BLOCK_SIZE: tl.constexpr, NUM_PROGS: tl.constexpr):
    """Reference semantics:
    flat = x.view(-1); idx = nonzero(flat); res = zeros_like(flat)
    res[idx] = (flat * multiplier)[idx]; out = res.view_as(x)

    i.e. out[n] = (x[n] * multiplier) if x[n] != 0 else 0
    Fixed grid of NUM_PROGS programs; each loops its tiles.
    """
    pid = tl.program_id(0)
    tile = pid * BLOCK_SIZE
    while tile < total:
        offs = tile + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        x = tl.load(X + offs, mask=mask)
        res = tl.where(x != 0.0, x * multiplier, 0.0)
        tl.store(Out + offs, res, mask=mask)
        tile += NUM_PROGS * BLOCK_SIZE


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier: float):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        total = x.numel()
        _nz_mul_kernel[(256,)](
            x, out, total, self.multiplier,
            BLOCK_SIZE=256, NUM_PROGS=256,
        )
        return out
