import torch
import triton
import triton.language as tl


@triton.jit
def _fused_sub_clamp_isin(Xp, Yp, Zp, Op,
                          xn, zn, znb,
                          mn, mx,
                          BX: tl.constexpr, BZ: tl.constexpr):
    pid = tl.program_id(0)
    ox = pid * BX + tl.arange(0, BX)
    vm = ox < xn
    xv = tl.load(Xp + ox, mask=vm, other=0.0)
    yv = tl.load(Yp + ox, mask=vm, other=0.0)
    sub = xv - yv
    clp = tl.maximum(tl.minimum(sub, mx), mn)
    acc = tl.zeros((BX,), tl.int32)
    zar = tl.arange(0, BZ)
    for kb in range(znb):
        zoff = kb * BZ + zar
        zmask = zoff < zn
        zval = tl.load(Zp + zoff, mask=zmask, other=-999999.0)
        cmp2 = (clp[:, None] == zval[None, :]) & (zmask[None, :])
        rmax = tl.max(cmp2.to(tl.int32), 1)
        acc += rmax
    final_bool = acc > 0
    tl.store(Op + ox, final_bool, mask=vm)


class ModelNew(torch.nn.Module):
    def __init__(self, min_value: float, max_value: float):
        super().__init__()
        self.min_value = float(min_value)
        self.max_value = float(max_value)

    def forward(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        xn = x.numel()
        zn = z.numel()
        out = torch.empty_like(x, dtype=torch.bool)
        BX = 32
        BZ = max(triton.next_power_of_2(zn), 2)
        znb = (zn + BZ - 1) // BZ
        grid = ((xn + BX - 1) // BX,)
        _fused_sub_clamp_isin[grid](
            x, y, z, out,
            xn, zn, znb,
            self.min_value, self.max_value,
            BX=BX, BZ=BZ,
        )
        return out
