import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(x_ptr, out_ptr, weight_ptr, CHANNELS: tl.constexpr, HW: tl.constexpr, HW_TILE: tl.constexpr):
    # Each program handles one batch element
    # x shape: (batch, CHANNELS, HW) where HW = height * width
    # PReLU: y = x if x > 0 else weight * x
    # Then normalize along dim=1 (channels): for each hw position, normalize across channels
    b = tl.program_id(0)
    w = tl.load(weight_ptr)
    c_offs = tl.arange(0, CHANNELS)

    # First pass: compute sum of squares for each hw position
    # We need to accumulate over all HW positions in tiles
    # But normalization is per-hw-position across channels, so we can process each hw tile independently
    # For each hw tile, load (CHANNELS, HW_TILE), apply PReLU, compute norm across channels, store

    for hw_start in range(0, HW, HW_TILE):
        hw_offs = hw_start + tl.arange(0, HW_TILE)
        hw_mask = hw_offs < HW
        # Load (CHANNELS, HW_TILE)
        x = tl.load(x_ptr + b * CHANNELS * HW + c_offs[:, None] * HW + hw_offs[None, :],
                    mask=hw_mask[None, :], other=0.0)
        # PReLU
        y = tl.where(x > 0, x, w * x)
        # Normalize along channel dim (axis=0)
        ss = tl.sum(y * y, axis=0)  # shape (HW_TILE,)
        norm = tl.sqrt(ss)
        norm = tl.where(norm == 0, 1, norm)
        result = y / norm[None, :]
        tl.store(out_ptr + b * CHANNELS * HW + c_offs[:, None] * HW + hw_offs[None, :], result,
                 mask=hw_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        out = torch.empty_like(x)
        batch = x.shape[0]
        channels = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        HW_TILE = 128
        _prelu_normalize_kernel[(batch,)](
            x, out, self.prelu.weight,
            CHANNELS=channels, HW=hw, HW_TILE=HW_TILE,
            num_warps=4,
        )
        return out
