import torch
import triton
import triton.language as tl


@triton.jit
def _triu_adaptive_avg_pool2d_kernel(
    X_ptr, OUT_ptr,
    N, C, H, W, OH, OW,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    TPB_OW: tl.constexpr,  # number of output w elements per program
):
    pid_m = tl.program_id(0)  # indexes over N*C*OH
    pid_ow = tl.program_id(1)  # indexes over OW // TPB_OW

    # Decode pid_m into n, c, oh
    # Layout: n * (C * OH) + c * OH + oh
    coh = C * OH
    n = pid_m // coh
    rem = pid_m % coh
    c = rem // OH
    oh = rem % OH

    ow_base = pid_ow * TPB_OW

    # Input row range for this oh
    sh = oh * (H // OH)  # since H/OH is exact (256/64=4)
    # Actually use proper adaptive formula:
    # sh = (oh * H) // OH
    # eh = sh + BLOCK_H  (since block size is uniform here)

    # For exact division case (H % OH == 0), block is uniform
    sh = (oh * H) // OH
    # sw varies per ow

    # Precompute input base pointer for this (n, c)
    x_base = X_ptr + n * C * H * W + c * H * W

    # Output base
    out_base = OUT_ptr + n * C * OH * OW + c * OH * OW + oh * OW

    # For each ow in this program's range
    for dw_out in tl.static_range(TPB_OW):
        ow = ow_base + dw_out
        sw = (ow * W) // OW

        # Load BLOCK_H x BLOCK_W input block
        # ih = sh + dh, iw = sw + dw
        # triu mask: iw >= ih  i.e., (sw + dw) >= (sh + dh)
        acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=X_ptr.dtype.element_ty)

        dh_offsets = tl.arange(0, BLOCK_H)
        dw_offsets = tl.arange(0, BLOCK_W)

        # 2D indices
        ih_2d = sh + dh_offsets[:, None]  # (BLOCK_H, 1)
        iw_2d = sw + dw_offsets[None, :]  # (1, BLOCK_W)

        # Load input block
        x_block = tl.load(x_base + ih_2d * W + iw_2d)  # (BLOCK_H, BLOCK_W)

        # triu mask: iw >= ih
        triu_mask = (iw_2d >= ih_2d).to(X_ptr.dtype.element_ty)  # (BLOCK_H, BLOCK_W)

        masked_x = x_block * triu_mask
        s = tl.sum(masked_x)

        # Adaptive avg pool divides by full block area
        # Block area = BLOCK_H * BLOCK_W (for uniform case)
        # More generally: (eh-sh) * (ew-sw) but here it's BLOCK_H * BLOCK_W
        block_area = tl.cast(BLOCK_H * BLOCK_W, X_ptr.dtype.element_ty)
        result = s / block_area

        tl.store(out_base + ow, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels

    def forward(self, x):
        N, C, H, W = x.shape
        OH = self.output_channels
        OW = self.output_channels

        x_contig = x.contiguous()
        out = torch.empty((N, C, OH, OW), dtype=x_contig.dtype, device=x_contig.device)

        # For H=256, OH=64: block_h = 4, block_w = 4
        # Compute block sizes (assuming uniform division)
        block_h = H // OH  # 4
        block_w = W // OW  # 4

        # Number of ow elements per program
        TPB_OW = 8

        grid_m = N * C * OH
        grid_ow = OW // TPB_OW

        _triu_adaptive_avg_pool2d_kernel[(grid_m, grid_ow)](
            x_contig, out,
            N, C, H, W, OH, OW,
            BLOCK_H=block_h,
            BLOCK_W=block_w,
            TPB_OW=TPB_OW,
        )

        return out
