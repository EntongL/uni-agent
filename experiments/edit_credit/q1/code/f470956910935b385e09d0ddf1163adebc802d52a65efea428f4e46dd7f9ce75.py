import torch
import triton
import triton.language as tl


@triton.jit
def _knp_cos_pow_powf_kernel(xp, yp, n_elem, power, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    m = offs < n_elem
    x = tl.load(xp + offs, mask=m)
    c = tl.cos(x)
    r = tl.math.pow(c, power)
    tl.store(yp + offs, r, mask=m)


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
        _knp_cos_pow_powf_kernel[grid](flat, out_flat, n_elem, self.power, BLK=BLK)
        return out_flat.reshape(shp)
