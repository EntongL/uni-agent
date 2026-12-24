import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _torch_all_reduction_kernel(
    X_ptr, OUT_ptr,
    D_dim,
    HW,
    x_sB, x_sD, x_sHW,
    o_sB, o_sHW,
    BLOCK_HW: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """
    Compute torch.all(x, dim=1, keepdim=True) for x of shape (B, D, H, W).
    Reduction over D dimension: result[b,0,h,w] = all_d (x[b,d,h,w] != 0)
    """
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    hw_offsets = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
    hw_mask = hw_offsets < HW

    # Accumulator: starts as 1 (True), multiplied by 0 if any zero found
    acc = tl.full((BLOCK_HW,), 1, dtype=tl.int32)

    d_arange = tl.arange(0, BLOCK_D)
    for d_start in tl.range(0, D_dim, BLOCK_D):
        d_vals = d_start + d_arange
        d_valid = d_vals < D_dim

        # 2D mask: (BLOCK_D, BLOCK_HW)
        mask_2d = d_valid[:, None] & hw_mask[None, :]
        # Pointer arithmetic for x[b, d, hw] in flattened (B, D, HW) layout
        ptrs_2d = (X_ptr + pid_b * x_sB
                   + d_vals[:, None] * x_sD
                   + hw_offsets[None, :] * x_sHW)
        tile = tl.load(ptrs_2d, mask=mask_2d, other=1.0)

        # Detect zeros in this D-block for each hw position
        zero_indicator = tl.where((tile == 0.0) & mask_2d, 1, 0)
        any_zero_in_block = tl.max(zero_indicator, axis=0)  # (BLOCK_HW,)
        acc = acc * (1 - any_zero_in_block)

    # Store uint8 result
    out_ptrs = OUT_ptr + pid_b * o_sB + hw_offsets * o_sHW
    tl.store(out_ptrs, acc.to(tl.uint8), mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.identity = nn.Identity(input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, D, H, W = x.shape
        HW = H * W

        # Make contiguous and get flat pointer for (B, D, HW) layout
        x_c = x.contiguous()
        x_bd_hw = x_c.view(B, D, HW)

        # Output buffer as uint8 (1 byte), same layout as bool
        out_u8 = torch.empty((B, HW), dtype=torch.uint8, device=x.device)

        BLOCK_HW = 256
        BLOCK_D = max(1, triton.next_power_of_2(D))

        # x_bd_hw strides: (D*HW, HW, 1)
        x_sB = D * HW
        x_sD = HW
        x_sHW = 1
        # out_u8 is (B, HW) contiguous: strides (HW, 1)
        o_sB = HW
        o_sHW = 1

        grid = (B, triton.cdiv(HW, BLOCK_HW))
        _torch_all_reduction_kernel[grid](
            x_bd_hw, out_u8,
            D, HW,
            x_sB, x_sD, x_sHW,
            o_sB, o_sHW,
            BLOCK_HW=BLOCK_HW,
            BLOCK_D=BLOCK_D,
        )

        # Reshape uint8 (B, HW) -> (B, 1, H, W) and reinterpret as bool
        out_shaped = out_u8.view(B, 1, H, W)
        out_bool = out_shaped.view(torch.bool)
        return self.identity(out_bool)
