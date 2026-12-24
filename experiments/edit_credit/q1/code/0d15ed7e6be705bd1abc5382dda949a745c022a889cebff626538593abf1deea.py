import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_kernel(X, Y, B, C, H, W,
                         CBLK: tl.constexpr, WBLK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    oc = tl.arange(0, CBLK)
    wc = tl.arange(0, WBLK)
    cmask = oc < C
    wmask = wc < W
    cvec = tl.where(cmask, oc, 0)
    for b in tl.range(pid, B, nprog):
        for h in tl.range(0, H):
            for w0 in tl.range(0, W, WBLK):
                wt = w0 + wc
                # load tile: shape [C, W] for one (b, h)
                xbase = X + b * C * H * W + h * W + wt
                x = tl.load(xbase + cvec[:, None] * H * W,
                            mask=cmask[:, None] & wmask[None, :], other=float('-inf'))
                # rank of each channel value among the C channels at every (h,w)
                # rank[c, w] = number of channels c' with x[c', w] < x[c, w]
                lt = (x[None, :, :] < x[:, None, :]).to(tl.int32)  # [C, C, W]
                rank = tl.sum(lt, 1)  # [C, W]
                # store to Y[(b, c, h, w)]
                ybase = Y + b * C * H * W + h * W + wt
                tl.store(ybase + oc[:, None] * H * W, rank,
                         mask=cmask[:, None] & wmask[None, :])


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        b, c, h, w = x.shape
        y = torch.empty((b, c, h, w), dtype=x.dtype, device=x.device)
        CBLK = max(c, 16)
        WBLK = 256
        _argsort_dim1_kernel[(256,)](x, y, b, c, h, w,
                                     CBLK=CBLK, WBLK=WBLK)
        return y
