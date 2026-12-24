import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_f32(x_ptr, y_ptr, oc_ptr, N, BS: tl.constexpr):
    pid = tl.program_id(0)
    rr = tl.arange(0, BS)
    rmask = (pid * BS + rr) < N
    cmask = rr < N
    mask = rmask[:, None] & cmask[None, :]
    off = (pid * BS + rr[:, None]) * N + rr[None, :]
    xv = tl.load(x_ptr + off, mask=mask)
    yv = tl.load(y_ptr + off, mask=mask)
    xv = tl.where(cmask[None, :] > (pid * BS + rr[:, None]), xv, 0.0)
    re = xv * tl.cos(yv)
    im = xv * tl.sin(yv)
    base = tl.cast(oc_ptr, tl.uint64)
    op = base + (2 * off).to(tl.uint64)
    tl.store(op.to(tl.pointer_type(tl.float64)), re.to(tl.float64), mask=mask)
    tl.store((op + 1).to(tl.pointer_type(tl.float64)), im.to(tl.float64), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x, y):
        xf = x.float().contiguous()
        yf = y.float().contiguous()
        N = xf.shape[0]
        if N == 0:
            return torch.empty((0, 0), dtype=torch.complex64, device=x.device)
        oc = torch.empty((N, N), dtype=torch.complex128, device=x.device)
        BS = 32
        _triu_polar_f32[(triton.cdiv(N, BS),)](xf, yf, oc, N, BS=BS)
        return oc.float().to(torch.complex64)
