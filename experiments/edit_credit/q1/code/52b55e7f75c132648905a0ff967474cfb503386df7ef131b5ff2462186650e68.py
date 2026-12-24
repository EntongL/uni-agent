import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(X, Y,
                        B, H, W,
                        HW,
                        C: tl.constexpr,
                        BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    offs_c = tl.arange(0, C)
    mask2 = (offs_h[:, None] < H) & (offs_w[None, :] < W)

    # base of the C-channel plane for this batch, contiguous (h*W+w)*C
    base = ((pid_b * H + offs_h[:, None]) * W + offs_w[None, :]) * C + offs_c[None, None, :]
    ptrs = X + base
    m = mask2[:, :, None]
    vals = tl.load(ptrs, mask=m, other=float('-inf'))

    flat = tl.reshape(vals, (BLOCK_H * BLOCK_W, C))
    mflat = tl.reshape(mask2, (BLOCK_H * BLOCK_W, 1))
    mflat = tl.broadcast_to(mflat, (BLOCK_H * BLOCK_W, C))

    # argmax over channels, first-occurrence tie-break (matches torch.argmax)
    idx = tl.argmax(flat, axis=1, tie_break_left=True)
    mvals = tl.where(mflat, flat, float('-inf'))
    mv = tl.max(mvals, axis=1)
    # masked rows -> 0 so the sinc below yields 1, matching torch (empty argmax -> 0)
    rowmask = tl.max(mflat, axis=1)
    idx = tl.where(rowmask, idx, 0)
    mv = tl.where(rowmask, mv, 0.0)

    pi = 3.14159265358979323846264338327950288
    ang = pi * mv
    sa = tl.sin(ang)
    denom = pi * idx.to(tl.float32)
    # sinc = sin(pi x)/(pi x), with sinc(0)=1
    sinc_val = tl.where(idx == 0, 1.0, sa / denom)
    sinc_val = tl.where(mv == 0.0, 1.0, sinc_val)

    oidx = (pid_b * HW + offs_h[:, None] * W + offs_w[None, :])
    tl.store(Y + oidx, sinc_val, mask=mask2)


def _launch(x, out, B, C, H, W):
    BLOCK_H = 1
    BLOCK_W = 128
    grid = (triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W), B)
    _argmax_sinc_kernel[grid](
        x, out, B, H, W, H * W,
        C=C,
        BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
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
