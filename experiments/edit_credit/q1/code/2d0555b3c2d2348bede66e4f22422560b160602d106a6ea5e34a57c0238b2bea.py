import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_realonly_f32(x_ptr, y_ptr, RE_ptr, IM_ptr, N, BS: tl.constexpr):
    pid = tl.program_id(0)
    rr = tl.arange(0, BS)
    rmask = (pid * BS + rr) < N
    cmask = rr < N
    mask = rmask[:, None] & cmask[None, :]
    off = (pid * BS + rr[:, None]) * N + rr[None, :]
    xv = tl.load(x_ptr + off, mask=mask)
    yv = tl.load(y_ptr + off, mask=mask)
    xv = tl.where(cmask[None, :] > (pid * BS + rr[:, None]), xv, 0.0)
    tl.store(RE_ptr + off, xv * tl.cos(yv), mask=mask)
    tl.store(IM_ptr + off, xv * tl.sin(yv), mask=mask)


@triton.jit
def _copy_realonly_f32(RE_ptr, IM_ptr, OC_ptr, N, BS: tl.constexpr):
    pid = tl.program_id(0)
    rr = tl.arange(0, BS)
    rmask = (pid * BS + rr) < N
    cmask = rr < N
    mask = rmask[:, None] & cmask[None, :]
    off = (pid * BS + rr[:, None]) * N + rr[None, :]
    re = tl.load(RE_ptr + off, mask=mask)
    im = tl.load(IM_ptr + off, mask=mask)
    base = OC_ptr.to(tl.uint64)
    op = base + (2 * off).to(tl.uint64)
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
        RE = torch.empty((N, N), dtype=torch.float32, device=x.device)
        IM = torch.empty((N, N), dtype=torch.float32, device=x.device)
        OC = torch.empty((N, N), dtype=torch.complex64, device=x.device)
        BS = 32
        grid = (triton.cdiv(N, BS),)
        _triu_polar_realonly_f32[grid](xf, yf, RE, IM, N, BS=BS)
        _copy_realonly_f32[grid](RE, IM, OC, N, BS=BS)
        return OC.to(torch.complex64)
