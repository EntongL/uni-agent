import torch
import triton
import triton.language as tl


@triton.jit
def _sub_clamp_isin_kernel(X_PTR, Y_PTR, Z_PTR, OUT_PTR,
                           total_x, z_len,
                           min_val, max_val,
                           BLOCK_SIZE: tl.constexpr,
                           Z_BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    x_offsets = block_start + tl.arange(0, BLOCK_SIZE)
    x_mask = x_offsets < total_x

    x_vals = tl.load(X_PTR + x_offsets, mask=x_mask, other=0.0)
    y_vals = tl.load(Y_PTR + x_offsets, mask=x_mask, other=0.0)

    sub_vals = x_vals - y_vals
    clamped = tl.minimum(tl.maximum(sub_vals, min_val), max_val)

    # Load z values (padded to Z_BLOCK_SIZE)
    z_offsets = tl.arange(0, Z_BLOCK_SIZE)
    z_mask = z_offsets < z_len
    z_vals = tl.load(Z_PTR + z_offsets, mask=z_mask, other=float('-inf'))

    # Broadcast compare: [BLOCK_SIZE, 1] == [1, Z_BLOCK_SIZE] -> [BLOCK_SIZE, Z_BLOCK_SIZE]
    eq = (clamped[:, None] == z_vals[None, :]).to(tl.int32)
    # Mask invalid z entries
    z_mask_int = z_mask.to(tl.int32)[None, :]
    eq = eq * z_mask_int
    # Reduce: max over axis=1 gives 1 if any match, 0 otherwise
    result = tl.max(eq, axis=1)  # [BLOCK_SIZE]

    result_bool = (result == 1)
    result_bool = tl.where(x_mask, result_bool, False)
    tl.store(OUT_PTR + x_offsets, result_bool, mask=x_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, min_value: float, max_value: float):
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.contiguous().reshape(-1)
        y_flat = y.contiguous().reshape(-1)
        z_flat = z.contiguous().reshape(-1)

        total_x = x_flat.numel()
        z_len = z_flat.numel()

        BLOCK_SIZE = triton.next_power_of_2(total_x)
        Z_BLOCK_SIZE = triton.next_power_of_2(z_len)

        out_flat = torch.empty(total_x, dtype=torch.bool, device=x.device)

        num_programs = (total_x + BLOCK_SIZE - 1) // BLOCK_SIZE

        _sub_clamp_isin_kernel[(num_programs,)](
            x_flat, y_flat, z_flat, out_flat,
            total_x, z_len,
            self.min_value, self.max_value,
            BLOCK_SIZE=BLOCK_SIZE,
            Z_BLOCK_SIZE=Z_BLOCK_SIZE,
        )

        return out_flat.reshape(orig_shape)
