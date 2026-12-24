import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_fmod_kernel(
    x_ptr,
    out_ptr,
    H,
    W,
    n_rows,
    shift_h,
    shift_w,
    modulus,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    # each program handles a contiguous chunk of the last (W) axis
    Wb = W * BLOCK

    for base in range(pid * Wb, n_rows * Wb, nprog * Wb):
        # row = which of the n_rows rows (batch*channel*h), w = within-row offset
        row = base // Wb
        w = base % Wb
        w = w // BLOCK + tl.arange(0, BLOCK)
        mask = w < W

        # torch.roll shifts along dims (-2, -1) with shifts (shift_h, shift_w)
        h = row % H
        src_h = (h - shift_h) % H
        src_w = (w - shift_w) % W

        # source offset: row-major, all values small (int32-safe)
        src_idx = (row * H + src_h) * W + src_w
        dst_idx = row * Wb + w

        x = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
        # torch.fmod(x, m) = x - m * trunc(x / m); trunc(t) = floor(t) - (t < 0)
        r = x / modulus
        q = tl.floor(r) - tl.where(r < 0, 1.0, 0.0)
        y = x - modulus * q
        tl.store(out_ptr + dst_idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amounts, modulus):
        super().__init__()
        self.shift_amounts = shift_amounts
        self.modulus = modulus

    def forward(self, x):
        shift_h, shift_w = self.shift_amounts
        out = torch.empty_like(x)
        shape = x.shape
        W = shape[-1]
        H = shape[-2]
        n_rows = 1
        for s in shape[:-2]:
            n_rows = n_rows * s

        BLOCK = 32
        grid = (256,)
        _roll_fmod_kernel[grid](
            x,
            out,
            H,
            W,
            n_rows,
            shift_h,
            shift_w,
            self.modulus,
            BLOCK=BLOCK,
        )
        return out
