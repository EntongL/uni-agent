import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_kernel(X, Y, B, C, H, W,
                         CBLK: tl.constexpr, WBLK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    off = tl.arange(0, CBLK)
    wc = tl.arange(0, WBLK)
    cmask = off < C
    wmask = wc < W
    cvec = tl.where(cmask, off, 0)
    for b in tl.range(pid, B, nprog):
        for h in tl.range(0, H):
            for w0 in tl.range(0, W, WBLK):
                wt = w0 + wc
                xrow = X + b * C * H * W + h * W + wt
                vals = tl.load(xrow + cvec[:, None] * H * W,
                               mask=cmask[:, None] & wmask[None, :], other=float('-inf'))
                lt = (vals[:, None, :] < vals[:, :, None]).to(tl.int32)
                le = (vals[:, None, :] <= vals[:, :, None]).to(tl.int32)
                rank = tl.sum(lt, 2) + tl.sum(le - lt, 2)
                rank = tl.where(cmask[:, None], rank, 0)
                addr = Y + b * C * H * W + (cvec[:, None] * H + h) * W + wt[None, :]
                tl.store(addr, rank, mask=cmask[:, None] & wmask[None, :])


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        b, c, h, w = x.shape
        y = torch.empty((b * c * h * w,), dtype=x.dtype, device=x.device)
        CBLK = max(c, 16)
        WBLK = 256
        _argsort_dim1_kernel[(256,)](x, y, b, c, h, w,
                                     CBLK=CBLK, WBLK=WBLK)
        return y
