import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_where_kernel(
    x_ptr, slope_ptr, out_ptr,
    M, C, K,  # dimensions: (M, C, K1*K2) flattened last two dims
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    total = M * C * K

    # We process elements in a flattened manner
    # For each element index, we need to figure out which channel it belongs to
    # Flatten index -> (m, c, k) where k is in [0, K)
    # idx = m * (C * K) + c * K + k

    mask = block_start < total
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total

    # Decompose flat index into (m, c, k)
    k = offsets % K
    tmp = offsets // K
    c = tmp % C
    m = tmp // C

    # Load x values
    x_vals = tl.load(x_ptr + offsets, mask=mask)

    # Load slope for each channel
    slope_vals = tl.load(slope_ptr + c, mask=mask)

    # Compute: where(x > 0, x, slope * x)
    result = tl.where(x_vals > 0, x_vals, slope_vals * x_vals)

    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, slope):
        super().__init__()
        self.num_parameters = num_parameters
        self.slope_init = slope
        # Register the PReLU weight as a buffer/parameter
        self.weight = nn.Parameter(torch.full((num_parameters,), slope, dtype=torch.float32))

    def forward(self, x):
        # x shape: (M, C, H, W) where C = num_parameters
        M, C, H, W = x.shape
        K = H * W
        x_2d = x.contiguous().view(M, C, K)
        # Flatten to 1D for the kernel
        x_flat = x_2d.contiguous().view(-1)
        out_flat = torch.empty_like(x_flat)

        total = M * C * K
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _prelu_where_kernel[grid](
            x_flat, self.weight, out_flat,
            M, C, K,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out_flat.view(M, C, H, W)
