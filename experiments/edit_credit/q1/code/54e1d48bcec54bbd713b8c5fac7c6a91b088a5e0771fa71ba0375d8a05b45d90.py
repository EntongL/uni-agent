import torch
import triton
import triton.language as tl


@triton.jit
def _probe_a(X, OUT, H, W, TILE):
    pid = tl.program_id(0)
    offs = pid * TILE + tl.arange(0, int(TILE))
    tl.store(OUT + offs, tl.load(X + offs), mask=offs < H * W)


@triton.jit
def _fwd_kernel(X, OUT, NCHW, H, W, NC, NH, TILE):
    pid_n = tl.program_id(0)
    pid_ch = tl.program_id(1)
    pid_w = tl.program_id(2)
    offs_ch = pid_ch * TILE + tl.arange(0, int(TILE))
    offs_w = pid_w * TILE + tl.arange(0, int(TILE))
    base = pid_n * NCHW
    for c in tl.range(0, NC):
        col_off = offs_ch[:, None] * W + offs_w[None, :]
        gridv = offs_ch[:, None] * W + offs_w[None, :]
        m = (offs_ch[:, None] < c * H + H) & (offs_w[None, :] < W)
        xrow = tl.load(X + base + c * (H * W) + col_off, mask=m, other=0.0)
        acc = tl.cumsum(xrow, 0)
        tl.store(OUT + base + c * (H * W) + col_off, acc + gridv.to(X.dtype.element_ty), mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        dtype = x.dtype
        dev = x.device
        B, C, H, W = x.shape
        x2d = x.reshape(B, C * H * W)
        out = torch.empty_like(x2d)
        PTILE = 8
        grid = (B, triton.cdiv(C * H, PTILE), triton.cdiv(W, PTILE))
        _fwd_kernel[grid](x2d, out, C * H * W, H, W, C, 1, PTILE)
        idx = torch.arange(C * H * W, device=dev, dtype=dtype).reshape(1, C, H, W)
        out += idx
        return out
