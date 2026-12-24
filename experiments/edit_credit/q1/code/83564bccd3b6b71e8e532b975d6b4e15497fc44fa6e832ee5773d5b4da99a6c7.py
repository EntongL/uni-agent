import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_f32(x_ptr, y_ptr, ocf_ptr, N, BS: tl.constexpr):
    # x, y : float32 (N, N)
    # ocf   : float32 flat view of a complex64 (N, N) buffer, length N*N*2
    #         element (i, j) stored as re at 2*off, im at 2*off+1
    pid = tl.program_id(0)
    rr = tl.arange(0, BS)
    row = pid * BS + rr[:, None]          # (BS, 1)
    col = rr[None, :]                     # (1, BS)
    rmask = row < N
    cmask = col < N
    mask = rmask & cmask                  # (BS, BS)
    off = row * N + col                   # (BS, BS)
    xv = tl.load(x_ptr + off, mask=mask, other=0.0)
    yv = tl.load(y_ptr + (row * N + col), mask=mask, other=0.0)
    # strict upper triangle: keep where col > row, else 0
    xv = tl.where(col > row, xv, 0.0)
    c = tl.cos(yv)
    s = tl.sin(yv)
    re = xv * c
    im = xv * s
    base = 2 * off
    tl.store(ocf_ptr + base, re, mask=mask)
    tl.store(ocf_ptr + base + 1, im, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x, y):
        x = x.float().contiguous()
        y = y.float().contiguous()
        N = x.shape[0]
        oc = torch.empty((N, N), dtype=torch.complex64, device=x.device)
        if N == 0:
            return oc
        ocf = oc.view(torch.float32).reshape(-1)
        BS = 32
        grid = (triton.cdiv(N, BS),)
        _triu_polar_f32[grid](x, y, ocf, N, BS=BS)
        return oc
