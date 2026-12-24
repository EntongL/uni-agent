import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_real_f32(x_ptr, y_ptr, re_ptr, im_ptr, N, BS: tl.constexpr):
    pid = tl.program_id(0)
    rr = tl.arange(0, BS)
    off2d = (pid * BS + rr[:, None]) * N + rr[None, :]
    mask = ((pid * BS + rr)[:, None] < N) & (rr[None, :] < N)
    xv = tl.load(x_ptr + off2d, mask=mask)
    yv = tl.load(y_ptr + off2d, mask=mask)
    xv = tl.where(rr[None, :] > (pid * BS + rr[:, None]), xv, 0.0)
    tl.store(re_ptr + off2d, xv * tl.cos(yv), mask=mask)
    tl.store(im_ptr + off2d, xv * tl.sin(yv), mask=mask)


@triton.jit
def _pack_c64(re_ptr, im_ptr, oc_ptr, N, BS: tl.constexpr):
    pid = tl.program_id(0)
    rr = tl.arange(0, BS)
    off2d = (pid * BS + rr[:, None]) * N + rr[None, :]
    mask = ((pid * BS + rr)[:, None] < N) & (rr[None, :] < N)
    re = tl.load(re_ptr + off2d, mask=mask)
    im = tl.load(im_ptr + off2d, mask=mask)
    base = tl.cast(oc_ptr, tl.uint64)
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
        re = torch.empty((N, N), dtype=torch.float32, device=x.device)
        im = torch.empty((N, N), dtype=torch.float32, device=x.device)
        oc = torch.empty((N, N), dtype=torch.complex64, device=x.device)
        BS = 32
        grid = (triton.cdiv(N, BS),)
        _triu_polar_real_f32[grid](xf, yf, re, im, N, BS=BS)
        _pack_c64[grid](re, im, oc, N, BS=BS)
        return oc
