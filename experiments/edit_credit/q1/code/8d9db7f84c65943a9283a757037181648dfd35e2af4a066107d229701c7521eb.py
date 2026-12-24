import torch
import triton
import triton.language as tl


@triton.jit
def _sub_clamp_isin_kernel(
    x_ptr, y_ptr, z_ptr, out_ptr,
    x_len, z_len,
    min_val, max_val,
    BLOCK_SIZE: tl.constexpr,
    Z_BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < x_len

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    diff = x - y
    clamped = tl.minimum(tl.maximum(diff, min_val), max_val)

    # Check if clamped value is in z
    # Load z values
    z_offsets = tl.arange(0, Z_BLOCK_SIZE)
    z_mask = z_offsets < z_len
    z_vals = tl.load(z_ptr + z_offsets, mask=z_mask, other=0.0)

    # For each element in clamped, check if it matches any z value
    # Expand clamped to (BLOCK_SIZE, 1) and z_vals to (1, Z_BLOCK_SIZE)
    clamped_expanded = clamped[:, None]  # (BLOCK_SIZE, 1)
    z_expanded = z_vals[None, :]  # (1, Z_BLOCK_SIZE)

    # Compare
    matches = (clamped_expanded == z_expanded)  # (BLOCK_SIZE, Z_BLOCK_SIZE)
    # Also need to mask out invalid z entries
    z_broadcast_mask = z_mask[None, :]  # (1, Z_BLOCK_SIZE)
    matches = matches & z_broadcast_mask

    # Any match along z dimension: cast to int, sum, check > 0
    matches_int = matches.to(tl.int32)
    result_int = tl.sum(matches_int, axis=1)  # (BLOCK_SIZE,)
    result = result_int > 0  # (BLOCK_SIZE,) bool

    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, min_value: float, max_value: float):
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        x_len = x.shape[0]
        z_len = z.shape[0]

        # Power-of-2 block sizes
        BLOCK_SIZE = triton.next_power_of_2(x_len)
        Z_BLOCK_SIZE = triton.next_power_of_2(z_len)

        # Cap block sizes to reasonable values
        BLOCK_SIZE = min(BLOCK_SIZE, 1024)
        Z_BLOCK_SIZE = min(Z_BLOCK_SIZE, 1024)

        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)

        grid = (triton.cdiv(x_len, BLOCK_SIZE),)

        _sub_clamp_isin_kernel[grid](
            x, y, z, out,
            x_len, z_len,
            self.min_value, self.max_value,
            BLOCK_SIZE=BLOCK_SIZE,
            Z_BLOCK_SIZE=Z_BLOCK_SIZE,
        )

        return out
