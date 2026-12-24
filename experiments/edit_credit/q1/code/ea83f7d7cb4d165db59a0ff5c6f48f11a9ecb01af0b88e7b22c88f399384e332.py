import torch
import triton
import triton.language as tl


@triton.jit
def _round_clamp_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        floorv = tl.floor(x)
        frac = tl.fmod(x, 1.0)
        xr = tl.where(frac < -0.5, floorv - 1.0,
                      tl.where(frac > 0.5, floorv + 1.0, floorv))
        res = tl.where(xr < 0, 0.0, xr)
        tl.store(out_ptr + idx, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _round_clamp_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
