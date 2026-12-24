import torch
import triton
import triton.language as tl


@triton.jit
def _cos_pow_fp_kernel(x_ptr, out_ptr, N, power_i, power_frac, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    c = tl.cos(tl.load(x_ptr + offs, mask=mask))
    cs = tl.maximum(c, 1e-30)
    lnc = tl.log(cs)
    r = tl.exp((power_i + power_frac) * lnc)
    if power_frac == 0:
        pi = power_i.to(tl.int32)
        r = tl.where(pi == 2, c * c, r)
        c2 = c * c
        r = tl.where(pi == 3, c2 * c, r)
        r = tl.where(pi == 4, c2 * c2, r)
        r = tl.where(pi == 5, c2 * c2 * c, r)
        c3 = c2 * c
        r = tl.where(pi == 6, c3 * c3, r)
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power: float):
        super().__init__()
        self.power = float(power)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numel = x.numel()
        xf = x.contiguous()
        flat = xf.reshape(-1)
        out = torch.empty_like(flat, dtype=torch.float32)
        if numel == 0:
            return out.reshape(x.shape)
        BLOCK_SIZE = 256
        pi = int(self.power)
        fr = self.power - float(pi)
        _cos_pow_fp_kernel[(numel // BLOCK_SIZE,)](flat, out, numel, pi, fr, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x.shape)
