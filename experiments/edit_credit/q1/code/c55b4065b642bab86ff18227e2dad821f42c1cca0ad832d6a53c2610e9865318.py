import math as _pm
import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice as _ld


@triton.jit
def _k_cospow(
    X, O, pw: tl.constexpr,
    NUM_ELEMS: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if NUM_ELEMS <= 1024:
        x = tl.load(X + offs)
        cosx = tl.cos(x)
        r = _ld.exp(_ld.log2f(tl.abs(cosx)) * _pm.log2(pw) + tl.sign(cosx) * (1.0e-17))
        tl.store(O + offs, r)
    else:
        for s in range(0, NUM_ELEMS, BLOCK):
            o2 = s + tl.arange(0, BLOCK)
            x2 = tl.load(X + o2)
            cx = tl.cos(x2)
            r2 = _ld.exp(_ld.log2f(tl.abs(cx)) * _pm.log2(pw) + tl.sign(cx) * (1.0e-17))
            tl.store(O + o2, r2)


class ModelNew(nn.Module):
    def __init__(self, power: float):
        super().__init__()
        self.power = float(power)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.reshape(-1)
        out = torch.empty_like(xf)
        NE = int(xf.numel())
        BL = 128 if NE > 1024 else 128
        _k_cospow[(NE // BL,)](xf, out, self.power, NE, BL)
        return out.reshape(x.shape)


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.tensor([0.0, 1.0, -1.0, 0.5, -0.5], dtype=torch.float32)
    got = ModelNew(2.0)(x)
    exp = torch.cos(x) ** 2.0
    print("OK", got.tolist(), exp.tolist(), float((got - exp).abs().max().item()))
