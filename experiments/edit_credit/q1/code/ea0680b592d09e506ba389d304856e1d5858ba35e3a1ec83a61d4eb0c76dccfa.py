import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_relu6_kernel(X, W, OUT,
                        M,  # total elements along (B*H*W) dimension per channel
                        C,  # num_features
                        BLOCK_M: tl.constexpr,
                        BLOCK_C: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)

    # Each program handles a tile of BLOCK_M elements for a range of BLOCK_C channels
    m_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    c_offsets = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    # X shape: (B, C, H, W) -> treat as (C, B*H*W) for simplicity
    # Actually let's treat as (B*C*H*W) flat but we need per-channel slope
    # Better: reshape conceptually as (C, M) where M = B*H*W
    # x[c, m] is at flat index c * M + m
    # But actual layout is (B, C, H, W), so element (b, c, h, w) is at b*C*H*W + c*H*W + h*W + w

    # Let's use a different approach: flat index over all elements
    # For each element at flat position i in (B, C, H, W):
    #   b = i // (C*H*W), c = (i // (H*W)) % C, etc.
    # This is complex. Let's instead launch grid over (B*H*W_tiles, C_tiles)
    # and handle the strided access.

    # Actually, simplest: treat the tensor as 1D of size B*C*H*W
    # For element at linear index idx in (B, C, H, W) row-major:
    #   The channel index c = (idx // (H*W)) % C
    # We need slope[c] for each element.

    # Let me use a 2D tiling approach:
    # Grid: (ceil_total_elements / BLOCK_SIZE,)
    # Each program handles BLOCK_SIZE consecutive elements
    # For each element, compute its channel index and load the slope

    pass


@triton.jit
def _prelu_relu6_elementwise(X, SLOPE, OUT,
                             total_elements,
                             HW,  # H * W
                             C,   # num_features
                             BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements

    # Load x values
    x_vals = tl.load(X + offsets, mask=mask)

    # Compute channel index for each element
    # Layout: (B, C, H, W) row-major
    # flat_idx = b * C * HW + c * HW + hw
    # c = (flat_idx // HW) % C
    c_idx = (offsets // HW) % C

    # Load slope for each element's channel
    slope_vals = tl.load(SLOPE + c_idx, mask=mask)

    # PReLU: x if x > 0 else slope * x
    prelu = tl.where(x_vals > 0, x_vals, slope_vals * x_vals)

    # ReLU6: clamp to [0, 6]
    result = tl.minimum(tl.maximum(prelu, 0.0), 6.0)

    tl.store(OUT + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, slope_init):
        super().__init__()
        self.prelu = nn.PReLU(num_features, init=slope_init)
        self.relu6 = nn.ReLU6()
        self.num_features = num_features

    def forward(self, x):
        x_shape = x.shape
        x_flat = x.reshape(-1)
        total_elements = x_flat.numel()
        C = self.num_features
        HW = x_shape[2] * x_shape[3] if x.ndim == 4 else 1

        out_flat = torch.empty_like(x_flat)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)

        _prelu_relu6_elementwise[grid](
            x_flat, self.prelu.weight, out_flat,
            total_elements, HW, C,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out_flat.reshape(x_shape)
