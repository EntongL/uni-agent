import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(x_ptr, w_ptr, out_ptr,
                         H, W, PH, PW,
                         N, C,
                         VALUE,
                         TILE: tl.constexpr):
    pid = tl.program_id(0)
    # output spatial dims
    OH = H + 2 * PH
    OW = W + 2 * PW
    # each program handles a 1D tile over the flattened (C, OH, OW) plane for one batch
    # total elements per batch = C * OH * OW
    elems_per_batch = C * OH * OW
    # loop over batches and tiles
    batch = pid // (elems_per_batch // TILE)
    tile_idx = pid % (elems_per_batch // TILE)
    # actually simpler: treat whole tensor as flat, but need per-element spatial coords.
    # We'll do a 2D approach: program handles one (batch, channel, row) strip.

    # Simpler: each program handles TILE contiguous output elements in the flattened output.
    # Output shape: (N, C, OH, OW), total = N*C*OH*OW
    total = N * C * OH * OW
    # flat index range for this program
    start = pid * TILE
    # loop in case total > grid*TILE
    for base in range(start, total, tl.num_programs(0) * TILE):
        offs = base + tl.arange(0, TILE)
        mask = offs < total
        # decompose flat index into (n, c, oh, ow)
        ow = offs % OW
        tmp = offs // OW
        oh = tmp % OH
        tmp = tmp // OH
        c = tmp % C
        n = tmp // C

        # source x coords: x is (N, C, H, W), padded by PH, PW
        # oh in [0, OH): source row = oh - PH, valid if 0 <= oh-PH < H
        src_h = oh - PH
        src_w = ow - PW
        valid = (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W) & mask
        # x flat index: ((n*C + c)*H + src_h)*W + src_w
        x_flat = ((n * C + c) * H + src_h) * W + src_w
        x_val = tl.load(x_ptr + x_flat, mask=valid, other=0.0)
        x_val = tl.where(valid, x_val, VALUE)
        # weight flat index: same as output flat index
        w_val = tl.load(w_ptr + offs, mask=mask, other=0.0)
        result = x_val + w_val * x_val
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        N, C, H, W = x.shape
        PH = self.pad_height
        PW = self.pad_width
        OH = H + 2 * PH
        OW = W + 2 * PW
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
        total = N * C * OH * OW
        TILE = 1024
        grid_size = (total + TILE - 1) // TILE
        # cap grid at 65535
        if grid_size > 65535:
            grid_size = 65535
        _pad_addcmul_kernel[(grid_size,)](
            x, self.weight, out,
            H, W, PH, PW, N, C,
            self.value,
            TILE=TILE,
        )
        return out
