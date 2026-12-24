import torch
import triton
import triton.language as tl


@triton.jit
def _sub_clamp_isin_kernel(X_ptr, Y_ptr, Z_ptr, OUT_ptr,
                           x_len, z_len,
                           min_val, max_val,
                           BLOCK_SIZE: tl.constexpr,
                           Z_BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    x_offsets = block_start + tl.arange(0, BLOCK_SIZE)
    x_mask = x_offsets < x_len

    x_vals = tl.load(X_ptr + x_offsets, mask=x_mask, other=0.0)
    y_vals = tl.load(Y_ptr + x_offsets, mask=x_mask, other=0.0)

    diff = x_vals - y_vals
    clamped = tl.maximum(tl.minimum(diff, max_val), min_val)

    # For each element in clamped, check if it exists in z
    # Load z in blocks and check membership
    z_found = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
    for z_start in tl.range(0, z_len, Z_BLOCK_SIZE):
        z_offsets = z_start + tl.arange(0, Z_BLOCK_SIZE)
        z_mask = z_offsets < z_len
        z_vals = tl.load(Z_ptr + z_offsets, mask=z_mask, other=0.0)
        # Compare clamped[:, None] == z_vals[None, :]
        match = (clamped[:, None] == z_vals[None, :]) & z_mask[None, :]
        # If any z matches, mark as found
        z_found = z_found | tl.reduce(match, 1, tl.max)

    out_vals = z_found.to(tl.int8)
    tl.store(OUT_ptr + x_offsets, out_vals, mask=x_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, min_value: float, max_value: float):
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        x_len = x.shape[0]
        z_len = z.shape[0]
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)

        BLOCK_SIZE = 64
        Z_BLOCK_SIZE = 64

        grid = (triton.cdiv(x_len, BLOCK_SIZE),)
        _sub_clamp_isin_kernel[grid](
            x, y, z, out,
            x_len, z_len,
            self.min_value, self.max_value,
            BLOCK_SIZE=BLOCK_SIZE,
            Z_BLOCK_SIZE=Z_BLOCK_SIZE,
        )
        return out
