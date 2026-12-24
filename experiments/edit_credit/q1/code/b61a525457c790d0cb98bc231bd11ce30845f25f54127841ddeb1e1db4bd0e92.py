import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_col(X, O, B, F, C, FBLK: tl.constexpr):
    # Reduce torch.any(torch.erf(x), dim=1) over the middle dim F.
    # x: (B, F, C) contiguous.  Output o: (B, C) bool, o[b,c] = any_f (erf(x[b,f,c]) != 0).
    # One program per (b, c) column, looping over the F elements in tiles of FBLK.
    pid = tl.program_id(0)
    c = pid % C
    b = pid // C
    # base offset of x[b, 0, c]
    base = b * (F * C) + c
    offs = tl.arange(0, FBLK)
    acc = tl.zeros((FBLK,), dtype=tl.int1)
    for f0 in range(0, F, FBLK):
        fm = f0 + offs
        mask = fm < F
        # x[b, f, c] at base + f*C
        x = tl.load(X + base + fm * C, mask=mask, other=0.0)
        e = tl.erf(x)
        acc |= (e != 0.0)
    r = tl.max(acc.to(tl.int32), 0) > 0
    tl.store(O + b * C + c, r)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, F, C = x.shape
        out = torch.empty((B, C), dtype=torch.bool, device=x.device)
        grid = (B * C,)
        _erf_any_col[grid](x, out, B, F, C, FBLK=128)
        return out
