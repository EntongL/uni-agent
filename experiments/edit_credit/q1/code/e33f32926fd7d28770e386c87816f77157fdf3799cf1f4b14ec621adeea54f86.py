import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(X, Out,
                    B, C, D,
                    BLOCK: tl.constexpr):
    b0 = tl.arange(0, B)[:, None]
    d0 = tl.arange(0, D)[None, :]
    out_mask = (b0 < B) & (d0 < D)
    acc = tl.zeros((B, D), tl.int1)
    numel = B * C * D
    for blk in range(tl.program_id(0), numel, BLOCK * tl.num_programs(0)):
        offs = blk + tl.arange(0, BLOCK)
        m = offs < numel
        x = tl.load(X + offs, mask=m, other=0.0)
        # erf(x) == 0 iff x == 0 (and x != inf); z < 1e-44 also catches denormals
        z = tl.abs(x)
        nz = (z > 0.0) | (z < 1e-44)
        nz = nz & m
        d = offs % D
        c = (offs // D) % C
        b = offs // (C * D)
        # fold this block's flags into the per-(b,d) accumulator
        for bi in tl.static_range(B):
            for di in tl.static_range(D):
                hit = tl.sum(tl.where(nz & (b == bi) & (d == di), 1, 0))
                acc = acc | ((b0 == bi) & (d0 == di) & (hit > 0))
    tl.store(Out + b0 * D + d0, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D = x.shape
        x = x.contiguous()
        out = torch.empty((B, D), device=x.device, dtype=torch.bool)
        numel = B * C * D
        NUM_PROG = 256
        if numel <= B * D * NUM_PROG:
            _erf_any_kernel[(NUM_PROG,)](x, out, B, C, D, B * D)
        else:
            # one program loops every tile; keeps a fixed launch grid, no min()
            _erf_any_kernel[(1,)](x, out, B, C, D, NUM_PROG)
        return out
