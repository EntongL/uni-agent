import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_2d_kernel(X_ptr, W_ptr, OUT_ptr,
                     N, C, H, W,
                     HWW,  # H * W
                     CHW,  # C * H * W
                     BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    # Tile offsets in H and W dimensions
    h_offsets = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w_offsets = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    # 2D mask
    mask_h = h_offsets < H
    mask_w = w_offsets < W
    mask_2d = mask_h[:, None] & mask_w[None, :]

    # Base pointer for this (n, c) slice
    base = X_ptr + pid_n * CHW + pid_c * HWW
    out_base = OUT_ptr + pid_n * CHW + pid_c * HWW

    # Load 2D tile: [BLOCK_H, BLOCK_W]
    # Address: base + h * W + w
    h_exp = h_offsets[:, None]  # [BLOCK_H, 1]
    w_exp = w_offsets[None, :]  # [1, BLOCK_W]
    offsets_2d = h_exp * W + w_exp  # [BLOCK_H, BLOCK_W]

    x_tile = tl.load(base + offsets_2d, mask=mask_2d)

    # Load scalar weight for this channel
    w_val = tl.load(W_ptr + pid_c)

    # PReLU: x if x > 0 else x * w_val
    result = tl.where(x_tile > 0, x_tile, x_tile * w_val)

    tl.store(out_base + offsets_2d, result, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, slope):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=slope)
        self.num_parameters = num_parameters

    def forward(self, x):
        x_contig = x.contiguous()
        N, C, H, W = x_contig.shape
        CHW = C * H * W
        HWW = H * W

        out = torch.empty_like(x_contig)
        weight = self.prelu.weight

        BLOCK_H = 16
        BLOCK_W = 32

        grid = (
            N,
            C,
            triton.cdiv(H, BLOCK_H),
            triton.cdiv(W, BLOCK_W),
        )

        _prelu_2d_kernel[grid](
            x_contig, weight, out,
            N, C, H, W,
            HWW, CHW,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )

        return out
