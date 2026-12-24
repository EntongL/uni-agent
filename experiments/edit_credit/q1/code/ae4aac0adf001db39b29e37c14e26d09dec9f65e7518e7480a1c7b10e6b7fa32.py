import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _clamp_pad_kernel(
    X,
    OUT,
    min_val,
    max_val,
    C, H, W,
    PL, PT, PR, PB,
    BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    base = pid_b * C + pid_c

    # padded spatial size
    PH = H + PT + PB
    PW = W + PL + PR
    row_stride = PW
    # channel offset within padded tensor (N,C,PH,PW)
    ch_off = base * PH * PW

    offs_w = tl.arange(0, BLOCK_W)
    for r in tl.range(0, H):
        in_row = (base * H + r) * W
        in_vals = tl.load(X + in_row + offs_w)
        in_vals = tl.minimum(tl.maximum(in_vals, min_val), max_val)
        out_row = ch_off + (r + PT) * row_stride + PL
        tl.store(OUT + out_row + offs_w, in_vals)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = pad_size
        self.padding_value = padding_value

    def forward(self, x):
        N, C, H, W = x.shape
        pl, pt, pr, pb = self.pad_size
        PH = H + pt + pb
        PW = W + pl + pr
        out = torch.full(
            (N, C, PH, PW), self.padding_value, dtype=x.dtype, device=x.device
        )

        BLOCK_W = 128
        while BLOCK_W < PW:
            BLOCK_W *= 2
        if BLOCK_W > PW:
            BLOCK_W = max(1, triton.next_power_of_2(PW))

        _clamp_pad_kernel[(N, C)](
            x, out,
            self.min_val, self.max_val,
            C, H, W,
            pl, pt, pr, pb,
            BLOCK_W=BLOCK_W,
        )
        return out
