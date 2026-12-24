import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_c64(x_ptr, y_ptr, o_ptr, N, BS: tl.constexpr):
    pid = tl.program_id(0)
    rr = tl.arange(0, BS)
    off2d = (pid * BS + rr[:, None]) * N + rr[None, :]
    rmask = (pid * BS + rr) < N
    mask = rmask[:, None] & (rr[None, :] < N)
    xv = tl.load(x_ptr + off2d, mask=mask)
    yv = tl.load(y_ptr + off2d, mask=mask)
    xv = tl.where(rr[None, :] > (pid * BS + rr[:, None]), xv, 0.0)
    re = xv * tl.cos(yv)
    im = xv * tl.sin(yv)
    base = tl.cast(o_ptr, tl.uint64)
    op = base + (2 * off2d).to(tl.uint64)
    tl.store(op.to(tl.pointer_type(tl.float32)), re, mask=mask)
    tl.store((op + 1).to(tl.pointer_type(tl.float32)), im, mask=mask)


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
        out = torch.empty((N, N), dtype=torch.complex64, device=x.device)
        _triu_polar_c64[(triton.cdiv(N, 32),)](xf, yf, out, N, BS=32)
        return out
