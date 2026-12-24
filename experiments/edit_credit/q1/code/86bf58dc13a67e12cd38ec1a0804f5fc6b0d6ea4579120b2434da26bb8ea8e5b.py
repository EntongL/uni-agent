import torch
import triton
import triton.language as tl


@triton.jit
def _nz_mul_kernel(X, Out, total, multiplier,
                   BLOCK_SIZE: tl.constexpr, FIXED_PROGRAMS: tl.constexpr):
    """Reference semantics:
    flat = x.view(-1); idx = nonzero(flat); res = zeros_like(flat)
    res[idx] = (flat * multiplier)[idx]; out = res.view_as(x)

    i.e. out[n] = (x[n] * multiplier) if x[n] != 0 else 0
    """
    pid = tl.program_id(0)
    start = pid * BLOCK_SIZE
    while start < total:
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        x = tl.load(X + offs, mask=mask)
        res = tl.where(x != 0.0, x * multiplier, 0.0)
        tl.store(Out + offs, res, mask=mask)
        start += FIXED_PROGRAMS * BLOCK_SIZE


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier: float):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        total = x.numel()
        if total == 0:
            return out
        BLOCK_SIZE = _next_pow2(max(1, min(1024, total)))
        # grid above 65535 programs can fail -> fixed 256 programs, loop tiles
        NUM_PROGS = min(256, _next_pow2((total + BLOCK_SIZE - 1) // BLOCK_SIZE))
        _nz_mul_kernel[(NUM_PROGS,)](
            x, out, total, self.multiplier,
            BLOCK_SIZE=BLOCK_SIZE, FIXED_PROGRAMS=NUM_PROGS,
        )
        return out
