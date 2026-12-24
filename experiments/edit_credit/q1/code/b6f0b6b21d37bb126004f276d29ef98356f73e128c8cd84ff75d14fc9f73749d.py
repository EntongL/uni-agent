import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_relu_kernel(
    X, OUT,
    N, C, H, W,
    OH, OW,
    TILE_H: tl.constexpr,
    TILE_W: tl.constexpr,
):
    # Each program handles one (n, c, oh, ow) output element
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow = tl.program_id(3)

    # Compute input region for this output pixel
    start_h = pid_oh * H // OH
    end_h = (pid_oh + 1) * H // OH
    start_w = pid_ow * W // OW
    end_w = (pid_ow + 1) * W // OW

    h_range = end_h - start_h
    w_range = end_w - start_w

    # Tile offsets
    offs_th = tl.arange(0, TILE_H)
    offs_tw = tl.arange(0, TILE_W)

    # Mask for valid elements
    mask_h = offs_th < h_range
    mask_w = offs_tw < w_range
    mask_2d = mask_h[:, None] & mask_w[None, :]

    # Load the 2D region: x[n, c, h, w] at offset n*C*H*W + c*H*W + h*W + w
    base_ptr = X + (pid_n * C + pid_c) * H * W
    h_offsets = start_h + offs_th
    w_offsets = start_w + offs_tw

    ptrs = base_ptr + h_offsets[:, None] * W + w_offsets[None, :]
    vals = tl.load(ptrs, mask=mask_2d, other=0.0)

    # Sum all valid elements and divide by count
    total = tl.sum(vals)
    count = tl.sum(mask_2d.to(X.dtype.element_ty))

    # Average and ReLU
    avg = total / count
    avg = tl.maximum(avg, tl.zeros((), dtype=X.dtype.element_ty))

    # Store scalar output: out[n, c, oh, ow] at offset n*C*OH*OW + c*OH*OW + oh*OW + ow
    out_ptr = OUT + (pid_n * C + pid_c) * OH * OW + pid_oh * OW + pid_ow
    tl.store(out_ptr, avg)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        OH, OW = self.output_size

        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        # Determine tile size to cover the max region
        max_region_h = (H + OH - 1) // OH + 1
        max_region_w = (W + OW - 1) // OW + 1
        TILE_H = triton.next_power_of_2(max_region_h)
        TILE_W = triton.next_power_of_2(max_region_w)

        grid = (N, C, OH, OW)
        _adaptive_avgpool2d_relu_kernel[grid](
            x, out,
            N, C, H, W,
            OH, OW,
            TILE_H=TILE_H,
            TILE_W=TILE_W,
        )
        return out
