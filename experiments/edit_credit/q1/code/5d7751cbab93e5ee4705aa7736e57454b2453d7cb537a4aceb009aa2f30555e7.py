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
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // OW
    col = pid % OW
    o_n = row // OH
    o_h = row % OH

    in_h = o_h - PH1
    in_w = col - PW1
    in_valid = (in_h >= 0) & (in_h < H) & (in_w >= 0) & (in_w < W)

    x = tl.load(X_ptr + ((o_n * H + in_h) * W + in_w), mask=in_valid, other=0.0)
    rad = (x * 0.017453292519943295) * SCALE
    tl.store(OUT_ptr + ((o_n * OH + o_h) * OW + col), rad, mask=in_valid)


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
        grid = (N * OH * OW,)
        _pad_deg2rad_kernel[grid](
            x, out,
            N, H, W, OH, OW,
            PW1, PW2, PH1, PH2,
            SCALE,
            BLOCK_SIZE=1,
        )
        return out
