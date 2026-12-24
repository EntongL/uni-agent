import torch
import triton
import triton.language as tl


@triton.jit
def _sub_clamp_isin_kernel(X_ptr, Y_ptr, Z_ptr, OUT_ptr,
                           x_len, z_len,
                           min_val, max_val,
                           BLOCK_SIZE: tl.constexpr, Z_BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    x_offsets = block_start + tl.arange(0, BLOCK_SIZE)
    x_mask = x_offsets < x_len

    x_vals = tl.load(X_ptr + x_offsets, mask=x_mask, other=0.0)
    y_vals = tl.load(Y_ptr + x_offsets, mask=x_mask, other=0.0)

    sub_vals = x_vals - y_vals
    clamped = tl.maximum(tl.minimum(sub_vals, max_val), min_val)

    # For each element in clamped, check if it is in z
    # Loop over z in blocks
    in_z = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
    z_block_start = tl.arange(0, Z_BLOCK_SIZE)
    for z_base in range(0, z_len, Z_BLOCK_SIZE):
        z_offsets = z_base + z_block_start
        z_mask = z_offsets < z_len
        z_vals = tl.load(Z_ptr + z_offsets, mask=z_mask, other=0.0)
        # Compare clamped [BLOCK_SIZE] vs z_vals [Z_BLOCK_SIZE] -> [BLOCK_SIZE, Z_BLOCK_SIZE]
        # We need to check if clamped[i] == z_vals[j] for any j
        # Reshape: clamped[:, None] == z_vals[None, :]
        match = (clamped[:, None] == z_vals[None, :]) & z_mask[None, :]
        # Any match along z dimension
        any_match = tl.max(match.to(tl.int32), axis=1).to(tl.int1)
        in_z = in_z | any_match

    out_mask = x_mask
    tl.store(OUT_ptr + x_offsets, in_z, mask=out_mask)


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
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        out_flat = out.reshape(-1)

        BLOCK_SIZE = 256
        Z_BLOCK_SIZE = min(triton.next_power_of_2(z_len), 1024)
        grid = (triton.cdiv(x_len, BLOCK_SIZE),)

        _sub_clamp_isin_kernel[grid](
            x_flat, y_flat, z_flat, out_flat,
            x_len, z_len,
            self.min_value, self.max_value,
            BLOCK_SIZE=BLOCK_SIZE,
            Z_BLOCK_SIZE=Z_BLOCK_SIZE,
        )
        return out
