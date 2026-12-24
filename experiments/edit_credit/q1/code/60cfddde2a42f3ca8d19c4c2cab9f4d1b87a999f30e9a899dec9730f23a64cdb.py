import torch
import triton
import triton.language as tl


@triton.jit
def _cos_pow_f32_kernel(x_ptr, y_ptr, n_elem, power, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask)
    cx = tl.cos(x)
    r = tl.where(cx < 0.0, tl.math.pow(cx, power), tl.math.exp(power * tl.math.log(cx)))
    tl.store(y_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power: float):
        super().__init__()
        self.power = float(power)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp = x.float().contiguous()
        orig_shape = x.shape
        xp_f = xp.reshape(-1)
        n_elem = xp_f.numel()
        yp = torch.empty_like(xp_f)
        BLK = 256
        grid = (triton.cdiv(n_elem, BLK),)
        _cos_pow_f32_kernel[grid](xp_f, yp, n_elem, self.power, BLK=BLK)
        return yp.reshape(orig_shape)
