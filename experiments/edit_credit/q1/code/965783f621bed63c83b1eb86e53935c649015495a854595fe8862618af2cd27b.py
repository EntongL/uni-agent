import torch
import triton
import triton.language as tl


@triton.jit
def _sub_clamp_isin_fused(x_ptr, y_ptr, z_ptr, out_ptr,
                          nx, nz,
                          lo, hi,
                          BS: tl.constexpr, BZ: tl.constexpr):
    p = tl.program_id(0)
    idx = p * BS + tl.arange(0, BS)
    bmask = idx < nx

    a = tl.load(x_ptr + idx, mask=bmask, other=0.0)
    b = tl.load(y_ptr + idx, mask=bmask, other=0.0)

    t = a - b
    t = tl.where(t < lo, lo, t)
    t = tl.where(t > hi, hi, t)

    zr = tl.arange(0, BZ)
    zmk = zr < nz
    zv = tl.load(z_ptr + zr, mask=zmk, other=0.0)

    mat = (t[:, None] == zv[None, :]) & zmk[None, :]
    hit = tl.max(mat.to(tl.int32), 1)
    bv = hit > 0
    tl.store(out_ptr + idx, bv, mask=bmask)


class ModelNew(torch.nn.Module):
    def __init__(self, min_value: float, max_value: float):
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        nx = x.numel()
        nz = z.numel()
        res = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BS = 16
        BZ = triton.next_power_of_2(nz)
        if BZ < 2:
            BZ = 2
        g = (triton.cdiv(nx, BS),)
        _sub_clamp_isin_fused[g](x, y, z, res, nx, nz, self.min_value, self.max_value, BS=BS, BZ=BZ)
        return res
