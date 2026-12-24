import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(X, Y,
                        B, H, W,
                        HW,
                        C: tl.constexpr,
                        BLOCK_W: tl.constexpr):
    # one program handles one batch row h across BLOCK_W width columns
    h = tl.program_id(0)
    wid = tl.program_id(1)
    b = tl.program_id(2)

    w0 = wid * BLOCK_W
    wc = w0 + tl.arange(0, BLOCK_W)
    c = tl.arange(0, C)

    wm = (wc < W)[:, None]                       # [BW,1]
    cm = (c < C)[None, :]                        # [1,C]
    cm1 = (c < C)[:, None]                       # [C,1]

    # elementwise pointer arithmetic, no cross-rank broadcast
    base = ((b * H + h) * W + w0) * C
    ptrs = X + base + wc[None, :] * C + c[:, None]
    m = cm1 & wm                                 # [C,BW]
    v = tl.load(ptrs, mask=m, other=float('-inf'))  # [C,BW]

    # argmax over channels per column, first-occurrence tie-break (torch.argmax)
    idx = tl.argmax(v, axis=0, tie_break_left=True)   # [BW]
    mv = tl.max(v, axis=0)                          # [BW]
    cmask = tl.max(cm, axis=0)                      # [BW] (1 if col valid)
    idx = tl.where(cmask, idx, 0)
    mv = tl.where(cmask, mv, 0.0)

    pi = 3.14159265358979323846264338327950288
    sa = tl.sin(pi * mv)
    denom = pi * idx.to(tl.float32)
    sinc_val = tl.where(idx == 0, 1.0, sa / denom)   # sinc(0)=1
    sinc_val = tl.where(mv == 0.0, 1.0, sinc_val)    # safe for masked cols

    yptrs = Y + (b * HW + h * W + w0) + wc
    tl.store(yptrs, sinc_val, mask=cmask)


def _launch(x, out, B, C, H, W):
    BLOCK_W = 128
    grid = (H, triton.cdiv(W, BLOCK_W), B)
    _argmax_sinc_kernel[grid](
        x, out, B, H, W, H * W,
        C=C,
        BLOCK_W=BLOCK_W,
    )
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H, W), device=x.device, dtype=x.dtype)
        _launch(x, out, B, C, H, W)
        return out
