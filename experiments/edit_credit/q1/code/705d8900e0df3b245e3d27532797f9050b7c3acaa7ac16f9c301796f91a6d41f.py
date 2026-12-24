import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(X, Y,
                        B, H, W,
                        HW,
                        C: tl.constexpr,
                        BLOCK_C: tl.constexpr,
                        BLOCK_W: tl.constexpr):
    h = tl.program_id(0)
    wid = tl.program_id(1)
    b = tl.program_id(2)

    # canonical fully-masked elementwise form: every dim is rank-1, no
    # reshape / cross-rank broadcast / 2D store.  One column per output
    # element; channels are the reduction axis (tl.max / tl.argmax axis=0).
    w0 = wid * BLOCK_W
    wcol = w0 + tl.arange(0, BLOCK_W)          # [BW]
    cc = tl.arange(0, BLOCK_C)                 # [BC]

    wm = (wcol < W)                            # [BW]
    cm = (cc < C)                              # [BC]
    mm = wm & cm[None, :]                      # [BC,BW]

    base = ((b * H + h) * W + w0) * C
    off = cc[:, None] * W + wcol[None, :]
    ptrs = X + base + off
    m = cm[:, None] & wm[None, :]              # [BC,BW]
    v = tl.load(ptrs, mask=m, other=float('-inf'))  # [BC,BW]

    idx = tl.argmax(v, axis=0, tie_break_left=True)   # [BW]
    mv = tl.max(v, axis=0)                          # [BW]
    cmask = tl.max(mm, axis=0)                      # [BW]
    idx = tl.where(cmask, idx, 0)
    mv = tl.where(cmask, mv, 0.0)

    pi = 3.14159265358979323846264338327950288
    sa = tl.sin(pi * mv)
    denom = pi * idx.to(tl.float32)
    sinc_val = tl.where(idx == 0, 1.0, sa / denom)
    sinc_val = tl.where(mv == 0.0, 1.0, sinc_val)

    yptrs = Y + (b * HW + h * W + w0) + wcol
    tl.store(yptrs, sinc_val, mask=wm)


def _launch(x, out, B, C, H, W):
    BLOCK_W = 64
    # smallest power-of-two >= C (channel count)
    BLOCK_C = 1
    while BLOCK_C < C:
        BLOCK_C *= 2
    grid = (H, triton.cdiv(W, BLOCK_W), B)
    _argmax_sinc_kernel[grid](
        x, out, B, H, W, H * W,
        C=C,
        BLOCK_C=BLOCK_C,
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
