import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_fmod_kernel(
    X,
    Y,
    total,
    H,
    W,
    SH,
    SW,
    modulus,
    BLOCK: tl.constexpr,
):
    # Load shifts as runtime values (avoid compile-time constant folding).
    shift_h = tl.load(SH).to(tl.int32)
    shift_w = tl.load(SW).to(tl.int32)

    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    Hf = H.to(tl.float32)
    Wf = W.to(tl.float32)
    for start in range(pid * BLOCK, total, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        offsf = offs.to(tl.float32)

        # Row (H dim) and column (W dim) index for each flattened position.
        row = tl.floor(tl.fdiv(offsf, Wf)).to(tl.int32)
        col = (offsf - row.to(tl.float32) * Wf).to(tl.int32)

        # torch.roll wraps: out[row, col] = in[(row - shift_h) % H, (col - shift_w) % W]
        sr = row - shift_h
        sc = col - shift_w
        src_row = (sr - tl.floor(tl.fdiv(sr.to(tl.float32), Hf)).to(tl.int32) * H).to(tl.int32)
        src_col = (sc - tl.floor(tl.fdiv(sc.to(tl.float32), Wf)).to(tl.int32) * W).to(tl.int32)
        src_off = src_row * W + src_col

        val = tl.load(X + src_off, mask=mask, other=0.0)
        # C-style fmod: x - m * trunc(x / m), trunc toward zero.
        q = val / modulus
        trunc = tl.where(q >= 0.0, tl.floor(q), -tl.floor(-q))
        out = val - modulus * trunc
        tl.store(Y + offs, out, mask=mask)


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
        total = x.numel()
        y = torch.empty_like(x)

        sh_t = torch.tensor([shift_h], device=x.device, dtype=torch.int32)
        sw_t = torch.tensor([shift_w], device=x.device, dtype=torch.int32)

        BLOCK = 256
        grid = (256,)
        _roll_fmod_kernel[grid](
            x,
            y,
            total,
            H,
            W,
            sh_t,
            sw_t,
            self.modulus,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return y
