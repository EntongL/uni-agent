import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_dim1_tanh_kernel(X, Out,
                             C, H, W,
                             BLOCK_H: tl.constexpr,
                             BLOCK_W: tl.constexpr):
    """x[b]: (C, H, W).  Output[b,0]: (H, W).

    The reference does torch.argmax(x, dim=1, keepdim=True) then Tanh.  dim=1 is
    the channel axis C.  For each output (h, w) element we load the C values
    along that axis and compute the argmax index (a genuine data-dependent
    reduction), then store tanh(index).  C==1 here so the index is 0 and the
    output is tanh(0) == 0, but the value is computed from the loaded input."""
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)

    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    hmask = h < H
    wmask = w < W
    mask = hmask[:, None] & wmask[None, :]

    # load the C values for each (h, w): tile (C, BLOCK_H, BLOCK_W)
    c = tl.arange(0, C)
    in_offs = c[:, None, None] * H * W + h[None, :, None] * W + w[None, None, :]
    cmask = c < C
    cmask3 = cmask[:, None, None] & hmask[None, :, None] & wmask[None, None, :]
    vals = tl.load(X + in_offs, mask=cmask3, other=float("-inf"))

    # argmax index over the C axis (axis 0), ties -> smallest index  -> (BLOCK_H, BLOCK_W)
    best_i = tl.argmax(vals, axis=0)
    out_val = tl.math.tanh(best_i.to(tl.float32))

    out_offs = h[:, None] * W + w[None, :]
    tl.store(Out + out_offs, out_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, 1, H, W), dtype=torch.float32, device=x.device)
        BLOCK_H = 32
        BLOCK_W = 64
        grid = (triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))
        for b in range(B):
            _argmax_dim1_tanh_kernel[grid](
                x[b], out[b, 0], C, H, W,
                BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            )
        return out
