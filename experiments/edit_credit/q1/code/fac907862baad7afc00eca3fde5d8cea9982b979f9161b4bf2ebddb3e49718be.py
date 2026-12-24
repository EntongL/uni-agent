import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator:
#   x = torch.all(x, dim=1, keepdim=True)   # logical AND reduce over dim=1 (size C)
#   x = self.identity(x)                    # nn.Identity -> unchanged
#
# Input x: (B, C, H, W) float32 contiguous. Output: (B, 1, H, W) bool where
# out[b,0,h,w] = AND over c of (x[b,c,h,w] != 0).
# For the episode shape C == 1 this reduces to elementwise (x != 0), but the kernel
# faithfully AND-reduces over the C axis so it stays correct for any C.


@triton.jit
def _torch_all_dim1_kernel(
    x_ptr,          # *float  x: (B, C, H, W) contiguous
    out_ptr,        # *i8     out: (B, 1, H, W) contiguous (bool viewed as int8)
    B, C, H, W,     # int dims
    HW,             # H * W
    HWx,            # H * W (x spatial stride block per c) == HW
    C_HW,           # C * HW (x batch stride)
    HW_out,         # H * W (out spatial extent per b) == HW
    BLOCK_C: tl.constexpr,   # covers full C axis (power-of-two padded)
    BLOCK_HW: tl.constexpr,  # number of (h,w) elems handled per program
):
    b = tl.program_id(0)
    hw_block = tl.program_id(1)

    hw_start = hw_block * BLOCK_HW
    hw_sel = hw_start + tl.arange(0, BLOCK_HW)          # flat spatial index in [0, HW)
    hw_valid = hw_sel < HW
    h = hw_sel // W
    w = hw_sel % W
    spatial = h * W + w                                  # == hw_sel, kept explicit

    c_off = tl.arange(0, BLOCK_C)
    c_valid = c_off < C

    # x offset[batch b, spatial i, c j] = b*C_HW + spatial_i + c_j*HW
    x_row = b * C_HW + spatial                            # (BLOCK_HW,)
    c_tile = x_row[:, None] + (c_off[None, :] * HW)       # (BLOCK_HW, BLOCK_C)
    load_mask = hw_valid[:, None] & c_valid[None, :]
    vals = tl.load(x_ptr + c_tile, mask=load_mask, other=0.0)   # (BLOCK_HW, BLOCK_C)

    nz8 = (vals != 0.0).to(tl.int8)                       # (BLOCK_HW, BLOCK_C)
    # count False among *valid* c entries; AND over dim is True iff no valid c is zero
    falses = tl.sum(tl.where(c_valid[None, :], (nz8 == 0).to(tl.int8), 0), axis=1)
    out_val = (falses == 0).to(tl.int8)                   # (BLOCK_HW,)

    # out offset[(b, 1, h, w)] contiguous = b*HW_out + spatial_i
    out_off = b * HW_out + spatial
    tl.store(out_ptr + out_off, out_val, mask=hw_valid)


def _next_pow2(n: int) -> int:
    r = 1
    while r < n:
        r <<= 1
    return r


class ModelNew(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x4 = x.contiguous()
        assert x4.dim() == 4, "ModelNew expects 4D input (B, C, H, W)"
        B, C, H, W = (int(s) for s in x4.shape)

        out = torch.empty((B, 1, H, W), dtype=torch.bool, device=x4.device)
        out_i8 = out.view(torch.int8)

        HW = H * W
        BLOCK_C = _next_pow2(max(1, C))

        # pick a spatial tile; keep total program count well under launch limits
        BLOCK_HW = 256
        while BLOCK_HW > HW:
            BLOCK_HW >>= 1
        if BLOCK_HW < 1:
            BLOCK_HW = 1
        # ensure BLOCK_HW is a power of two and >= 1 (HW power-of-two already for this ep)
        n_hw_blocks = (HW + BLOCK_HW - 1) // BLOCK_HW
        grid = (B, n_hw_blocks)
        _torch_all_dim1_kernel[grid](
            x4, out_i8, B, C, H, W,
            HW, HW, C * HW, HW,
            BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW,
        )
        return out
