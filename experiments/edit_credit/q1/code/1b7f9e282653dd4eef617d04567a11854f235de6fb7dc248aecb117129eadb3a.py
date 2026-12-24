import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_fmod_kernel(
    X,
    Y,
    H,
    W,
    shift_h,
    shift_w,
    modulus,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    total = H * W
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.float32)
    mask = offs < total

    # Row (H dim) and column (W dim) index for each flattened position.
    # Use float division + floor to avoid integer // and % (unreliable on this NPU).
    Wf = W.to(tl.float32)
    Hf = H.to(tl.float32)
    row = tl.floor(tl.fdiv(offs, Wf)).to(tl.int32)
    col = (offs - row.to(tl.float32) * Wf).to(tl.int32)

    # torch.roll wraps: out[row, col] = in[(row - shift_h) % H, (col - shift_w) % W]
    sr = row - shift_h
    sc = col - shift_w
    # positive wrap via floor-division, computed in float to avoid int %
    src_row = (sr - tl.floor(tl.fdiv(sr.to(tl.float32), Hf)).to(tl.int32) * H).to(tl.int32)
    src_col = (sc - tl.floor(tl.fdiv(sc.to(tl.float32), Wf)).to(tl.int32) * W).to(tl.int32)
    src_off = src_row * W + src_col

    val = tl.load(X + src_off, mask=mask, other=0.0)

    # C-style fmod: x - m * trunc(x / m), trunc toward zero.
    q = tl.fdiv(val, modulus)
    trunc = tl.where(q >= 0.0, tl.floor(q), -tl.floor(-q))
    out = val - modulus * trunc
    tl.store(Y + offs.to(tl.int32), out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amounts, modulus):
        super().__init__()
        self.shift_amounts = shift_amounts
        self.modulus = modulus

    def forward(self, x):
        x = x.contiguous()
        shift_h = self.shift_amounts[0]
        shift_w = self.shift_amounts[1]
        H = x.shape[-2]
        W = x.shape[-1]
        numel = x.numel()
        y = torch.empty_like(x)

        BLOCK = 256
        grid = (triton.cdiv(numel, BLOCK),)
        _roll_fmod_kernel[grid](
            x,
            y,
            H,
            W,
            shift_h,
            shift_w,
            self.modulus,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return y
