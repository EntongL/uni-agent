import torch
import triton
import triton.language as tl


@triton.jit
def _sub_clamp_isin_kernel(
    x_ptr, y_ptr, z_ptr, out_ptr,
    x_len, z_len,
    min_value, max_value,
    BLOCK_SIZE: tl.constexpr,
    Z_BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    x_offsets = block_start + tl.arange(0, BLOCK_SIZE)
    x_mask = x_offsets < x_len

    x_vals = tl.load(x_ptr + x_offsets, mask=x_mask, other=0.0)
    y_vals = tl.load(y_ptr + x_offsets, mask=x_mask, other=0.0)

    sub_vals = x_vals - y_vals
    clamped = tl.maximum(tl.minimum(sub_vals, max_value), min_value)

    # Check if clamped value is in z: loop over z in blocks
    isin_result = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
    z_offset_base = tl.arange(0, Z_BLOCK_SIZE)
    for z_start in range(0, z_len, Z_BLOCK_SIZE):
        z_offsets = z_start + z_offset_base
        z_mask = z_offsets < z_len
        z_vals = tl.load(z_ptr + z_offsets, mask=z_mask, other=0.0)
        # Compare clamped (BLOCK_SIZE,) with z_vals (Z_BLOCK_SIZE,) -> (BLOCK_SIZE, Z_BLOCK_SIZE)
        # We need element-wise: for each x element, is there any z element equal?
        # Reshape: clamped is (BLOCK_SIZE, 1), z_vals is (1, Z_BLOCK_SIZE)
        match = (clamped[:, None] == z_vals[None, :]) & z_mask[None, :]
        # Any match along z dimension
        any_match = tl.max(match.to(tl.int32), axis=1).to(tl.int1)
        isin_result = isin_result | any_match

    tl.store(out_ptr + x_offsets, isin_result, mask=x_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, min_value: float, max_value: float):
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        x_len = x.numel()
        z_len = z.numel()
        x_flat = x.reshape(-1)
        y_flat = y.reshape(-1)
        z_flat = z.reshape(-1)
        out = torch.empty(x_flat.shape, dtype=torch.bool, device=x.device)

        BLOCK_SIZE = 64
        Z_BLOCK_SIZE = 64
        grid = (triton.cdiv(x_len, BLOCK_SIZE),)

        _sub_clamp_isin_kernel[grid](
            x_flat, y_flat, z_flat, out,
            x_len, z_len,
            self.min_value, self.max_value,
            BLOCK_SIZE=BLOCK_SIZE,
            Z_BLOCK_SIZE=Z_BLOCK_SIZE,
        )
        return out.reshape(x.shape)
