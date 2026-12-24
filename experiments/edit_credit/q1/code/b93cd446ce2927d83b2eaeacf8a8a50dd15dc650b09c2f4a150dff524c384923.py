import torch
import triton
import triton.language as tl


@triton.jit
def _knp_cosonly_final_kernel(xp, yp, n_elem, power, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    m = offs < n_elem
    x = tl.load(xp + offs, mask=m)
    c = tl.cos(x)
    n = -c
    L1 = tl.log(c)
    L2 = tl.log(n)
    e1 = tl.exp(power * L1)
    e2 = tl.exp(power * L2)
    p1 = tl.pow(e1, e2)
    p2 = tl.pow(c, e2)
    p3 = tl.pow(n, e2)
    e3 = tl.exp(p1)
    e4 = tl.exp(p2)
    e5 = tl.exp(p3)
    a1 = e1 * e2
    a2 = e3 * e4
    a3 = e5 * a2
    b1 = c * a3
    b2 = c * b1
    b3 = b2 * c
    out = b3 * power
    tl.store(yp + offs, out, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, power: float):
        super().__init__()
        self.power = float(power)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float().contiguous()
        shp = x.shape
        flat = xf.reshape(-1)
        n_elem = int(flat.numel())
        out_flat = torch.empty_like(flat)
        BLK = 1024
        grid = (triton.cdiv(n_elem, BLK),)
        _knp_cosonly_final_kernel[grid](flat, out_flat, n_elem, self.power, BLK=BLK)
        return out_flat.reshape(shp)
