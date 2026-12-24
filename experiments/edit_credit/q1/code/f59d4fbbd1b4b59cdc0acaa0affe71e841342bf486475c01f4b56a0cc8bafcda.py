import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_c_add_grid_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    BC: tl.constexpr,
):
    pid = tl.program_id(0)
    w = pid % W
    h = (pid // W) % H
    b = pid // (W * H)

    # row index for element (b, c, h, w)
    base = (b * C + h * W + w)

    # seed accumulator dtype from a (masked) load; C>=1 always holds here
    seed = tl.load(x_ptr + base, mask=(C > 0))
    run = tl.zeros((BC,), dtype=seed.dtype)

    for c0 in range(0, C, BC):
        offs = c0 + tl.arange(0, BC)
        mask = offs < C
        idx = base + offs * (H * W)
        x = tl.load(x_ptr + idx, mask=mask)
        run += x
        # meshgrid stack offset: channel coord c plus fixed (h + w)
        off = (offs + h + w).to(x.dtype)
        tl.store(out_ptr + idx, run + off, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        BC = triton.next_power_of_2(max(1, C))
        grid = (B * H * W,)
        _cumsum_c_add_grid_kernel[grid](x, out, B, C, H, W, BC=BC)
        return out
