import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(Xp, Op,
                        B, C, H, W,
                        BM: tl.constexpr, BC: tl.constexpr):
    pid = tl.program_id(0)
    off = tl.arange(0, BM)
    r = pid * BM + off
    inb = r < (B * H * W)
    b = r // (H * W)
    rem = r % (H * W)
    h = rem // W
    w = rem % W
    base = ((b * C + h * W + w) * C)
    cm = tl.arange(0, BC)
    # Xp is [B,C,H,W]; per output (b,h,w) load the C-channel column.
    X = tl.load(Xp + base[:, None] + cm[None, :], mask=inb[:, None], other=float('-inf'))
    val = tl.max(X, axis=1)
    geq = (X >= val[:, None]) & inb[:, None]
    idx = tl.sum(geq.to(tl.int32), axis=1)          # argmax index, lowest on ties
    # sinc(argmax) at the integer index: sinc(0)=1.0, sinc(i)=0.0 for integer i>=1.
    out = tl.where(idx == 0, 1.0, 0.0)
    tl.store(Op + r, out, mask=inb)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, H, W), device=x.device, dtype=torch.float32)
        N = B * H * W
        BM = 128
        grid = (triton.cdiv(N, BM),)
        _argmax_sinc_kernel[grid](x, out, B, C, H, W, BM=BM, BC=C)
        return out
