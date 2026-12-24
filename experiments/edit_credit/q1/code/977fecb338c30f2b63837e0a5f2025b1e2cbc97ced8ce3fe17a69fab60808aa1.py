import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    X_ptr, OUT_ptr,
    N, H, W, OH, OW,
    PW1, PW2, PH1, PH2,
    SCALE,
    ROWS_PER_PROG,
    NUM_PROGS,
    BLOCK_W: tl.constexpr,
):
    base = tl.program_id(0) * ROWS_PER_PROG
    end = tl.minimum(base + ROWS_PER_PROG, N * OH)

    r = base
    while r < end:
        o_n = r // OH
        o_h = r % OH
        in_h = o_h - PH1
        h_valid = (in_h >= 0) & (in_h < H)

        col = tl.arange(0, BLOCK_W)
        w_mask = col < OW
        in_w = col - PW1
        in_valid = h_valid & w_mask & (in_w >= 0) & (in_w < W)

        x = tl.load(X_ptr + ((o_n * H + in_h) * W + in_w), mask=in_valid, other=0.0)
        rad = (x * 0.017453292519943295) * SCALE
        tl.store(OUT_ptr + (r * OW + col), rad, mask=in_valid)

        r += 1


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        assert C == 1
        PW1 = self.pad_width_1
        PW2 = self.pad_width_2
        PH1 = self.pad_height_1
        PH2 = self.pad_height_2
        SCALE = float(self.radian_scaling)

        OH = H + PH1 + PH2
        OW = W + PW1 + PW2

        out = torch.zeros((N, 1, OH, OW), dtype=x.dtype, device=x.device)

        total_rows = N * OH
        NUM_PROGS = 256
        rows_per_prog = (total_rows + NUM_PROGS - 1) // NUM_PROGS
        BLOCK_W = triton.next_power_of_2(OW)

        _pad_deg2rad_kernel[(NUM_PROGS,)](
            x, out,
            N, H, W, OH, OW,
            PW1, PW2, PH1, PH2,
            SCALE,
            rows_per_prog,
            NUM_PROGS,
            BLOCK_W=BLOCK_W,
        )
        return out
