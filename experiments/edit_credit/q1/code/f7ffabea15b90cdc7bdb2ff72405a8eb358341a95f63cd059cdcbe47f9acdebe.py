import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(X, OUT, HW, W, ROWSTRIDE, BLK: tl.constexpr):
    # one program per (b, r) row of the output; r is the H-dim index, c0 the W-dim index.
    # X is [B*C, HW]; flat X[b,r,c,w] == b*3HW + r*3HW + c*HW + w.  With r=pid0 and
    # c0=offs (offs<W):  X[r][c][w] == r*ROWSTRIDE + c*HW + c0, so the three channel
    # loads differ by exactly HW (contiguous within the row).
    r = tl.program_id(0)
    c0 = tl.arange(0, BLK)
    wmask = c0 < W
    x0base = r * ROWSTRIDE + c0
    # argmax over the 3 channels; strict '>' => lowest channel wins ties (torch.argmax)
    x0 = tl.load(X + x0base, mask=wmask, other=float("-inf"))
    x1 = tl.load(X + x0base + HW, mask=wmask, other=float("-inf"))
    x2 = tl.load(X + x0base + 2 * HW, mask=wmask, other=float("-inf"))
    cur_v = x0
    cur_i = tl.where(wmask, 0.0, 0.0)
    b1 = x1 > cur_v
    cur_v = tl.where(b1, x1, cur_v)
    cur_i = tl.where(b1, 1.0, cur_i)
    b2 = x2 > cur_v
    cur_v = tl.where(b2, x2, cur_v)
    cur_i = tl.where(b2, 2.0, cur_i)
    # sinc(float32 index) for index in {0,1,2}: sinc(0)=1, sinc(1)=0, sinc(2)=0
    outval = tl.where(cur_i, 0.0, 1.0)
    tl.store(OUT + r * HW + c0, outval, mask=wmask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x = x.contiguous()
        HW = H * W
        x2d = x.view(B * C, HW)
        out = torch.empty((B * H * W,), dtype=torch.float32, device=x.device)
        # one tile per row (W contiguous floats); BLK = pow2(W), a small local buffer.
        BLK = triton.next_power_of_2(W)
        NROWS = B * H
        _argmax_sinc_kernel[(NROWS,)](x2d, out, HW, W, 3 * HW, BLK)
        return out.view(B, H, W)
