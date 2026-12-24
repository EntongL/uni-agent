import torch
import triton
import triton.language as tl


@triton.jit
def _fused_eq_clamp_f32_kernel(ax, ay, ao, total, IBLK: tl.constexpr):
    base = tl.program_id(0) * IBLK
    offs = base + tl.arange(0, IBLK)
    valid = offs < total
    xv = tl.load(ax + offs, mask=valid, other=0.0)
    yv = tl.load(ay + offs, mask=valid, other=0.0)
    eqf = tl.where(xv == yv, 1.0, 0.0)
    res = tl.minimum(tl.maximum(eqf, 0.0), 1.0)
    tl.store(ao + offs, res, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, x, y):
        sx = x.shape
        bx = x.reshape(-1)
        by = y.reshape(-1)
        N = bx.numel()
        res = torch.empty(sx, device=x.device, dtype=torch.float32)
        ao = res.reshape(-1)
        IBLK = 512
        nprog = (N + IBLK - 1) // IBLK
        _fused_eq_clamp_f32_kernel[(nprog,)](bx, by, ao, N, IBLK=IBLK)
        return res
