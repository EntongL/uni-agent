import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_ch_grid_kernel(xp, outp, dim, H, W, CH_W, BW):
    b = tl.program_id(0)
    hw = tl.program_id(1)
    c0 = tl.arange(0, 16)
    m = tl.arange(0, 64)
    ch_off = b * CH_W + c0[:, None] * W + hw
    xk = tl.load(xp + ch_off)
    cs = tl.cumsum(xk, 0)
    cidx = c0.to(tl.float32)
    gval = (hw // W).to(tl.float32) * H + (hw % W).to(tl.float32)
    rmask = (c0[:, None] < dim) & (m[None, :] < BW)
    tl.store(outp + ch_off + m[None, :], cs + gval, mask=rmask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        dim = self.dim
        if x.dim() == 4 and dim == 1:
            B, C, H, W = x.shape
            out = torch.empty_like(x)
            BW = triton.next_power_of_2(W)
            _cumsum_ch_grid_kernel[(B, H * W)](
                x, out, dim, H, W, C * H * W, B * C * H * W
            )
            return out
        xc = torch.cumsum(x, dim)
        grids = torch.meshgrid(*[torch.arange(s) for s in x.shape[1:]], indexing="ij")
        g = torch.stack(grids, dim=0)
        return xc + g.to(x.device)
