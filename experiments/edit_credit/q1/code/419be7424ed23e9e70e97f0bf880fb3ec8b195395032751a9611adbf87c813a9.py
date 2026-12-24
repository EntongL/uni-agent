import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    stride = num_progs * BLOCK
    for base in range(0, n_elements, stride):
        offs = base + pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        x = tl.abs(x)
        y = x + 1.0
        r = 1.0 / y
        r2 = r * r
        series = (1.0 / 12.0 * r2
                  - 1.0 / 360.0 * r2 * r2
                  + 1.0 / 1260.0 * r2 * r2 * r2
                  - 1.0 / 1680.0 * r2 * r2 * r2 * r2
                  + 1.0 / 1188.0 * r2 * r2 * r2 * r2 * r2
                  - 691.0 / 360360.0 * r2 * r2 * r2 * r2 * r2 * r2)
        psi_y = tl.log(y) - 0.5 / y - series
        psi = tl.where(x < 1.0, psi_y - 1.0 / x, psi_y)
        tl.store(out_ptr + offs, psi, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (256,)
        _abs_digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK,
                                  num_warps=4)
        return out
