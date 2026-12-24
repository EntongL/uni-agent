import torch
import triton
import triton.language as tl


@triton.jit
def _sub_clamp_isin_kernel(X_ptr, Y_ptr, Z_ptr, OUT_ptr,
                           mn, mx,
                           x_len, z_len,
                           BLOCK_X: tl.constexpr, BLOCK_Z: tl.constexpr):
    pid = tl.program_id(0)
    x_offsets = pid * BLOCK_X + tl.arange(0, BLOCK_X)
    x_mask = x_offsets < x_len

    x_vals = tl.load(X_ptr + x_offsets, mask=x_mask, other=0.0)
    y_vals = tl.load(Y_ptr + x_offsets, mask=x_mask, other=0.0)

    sub_vals = x_vals - y_vals
    clamped = tl.maximum(tl.minimum(sub_vals, mx), mn)

    # Check isin: for each element in clamped, check if any z element matches
    # Loop over z in blocks
    isin_result = tl.zeros((BLOCK_X,), dtype=tl.int8)
    for z_start in range(0, z_len, BLOCK_Z):
        z_offsets = z_start + tl.arange(0, BLOCK_Z)
        z_mask = z_offsets < z_len
        z_vals = tl.load(Z_ptr + z_offsets, mask=z_mask, other=0.0)
        # Compare clamped[:, None] == z_vals[None, :]
        match = (clamped[:, None] == z_vals[None, :]).to(tl.int8)
        # If any match along z dimension, set isin
        any_match = tl.max(tl.where(z_mask[None, :], match, 0), axis=1)
        isin_result = isin_result | any_match

    out_mask = x_mask & (isin_result.to(tl.int1) != 0)
    # Store as bool (int8)
    tl.store(OUT_ptr + x_offsets, isin_result, mask=x_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, min_value: float, max_value: float):
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        x_len = x.shape[0]
        z_len = z.shape[0]
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)

        BLOCK_X = 64
        BLOCK_Z = 64
        grid = (triton.cdiv(x_len, BLOCK_X),)

        _sub_clamp_isin_kernel[grid](
            x, y, z, out,
            self.min_value, self.max_value,
            x_len, z_len,
            BLOCK_X=BLOCK_X, BLOCK_Z=BLOCK_Z,
        )
        return out
