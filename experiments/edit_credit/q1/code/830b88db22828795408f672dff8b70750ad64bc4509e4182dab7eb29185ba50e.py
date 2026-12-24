import torch
import triton
import triton.language as tl


@triton.jit
def _sub_clamp_isin_kernel(X_ptr, Y_ptr, Z_ptr, OUT_ptr,
                           x_len, z_len,
                           min_val, max_val,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < x_len

    x = tl.load(X_ptr + offs, mask=mask)
    y = tl.load(Y_ptr + offs, mask=mask)

    diff = x - y
    diff = tl.maximum(diff, min_val)
    diff = tl.minimum(diff, max_val)

    # isin: check if diff[i] is in z
    # Load z values and compare
    z_offs = tl.arange(0, BLOCK_SIZE)
    z_mask = z_offs < z_len
    z_vals = tl.load(Z_ptr + z_offs, mask=z_mask, other=0.0)

    # Compare each diff element against each z element
    # diff shape: (BLOCK_SIZE,), z_vals shape: (BLOCK_SIZE,)
    # We need: for each i, exists j such that diff[i] == z[j]
    # Use broadcasting: diff[:, None] == z_vals[None, :]
    diff_expanded = diff[:, None]  # (BLOCK_SIZE, 1)
    z_expanded = z_vals[None, :]   # (1, BLOCK_SIZE)
    eq = (diff_expanded == z_expanded)  # (BLOCK_SIZE, BLOCK_SIZE)
    # Mask out invalid z entries
    z_mask_broadcast = z_mask[None, :]  # (1, BLOCK_SIZE)
    eq = tl.where(z_mask_broadcast, eq, False)
    result = tl.max(eq.to(tl.int32), axis=1).to(tl.int1)  # (BLOCK_SIZE,)

    tl.store(OUT_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, min_value: float, max_value: float):
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        x_len = x.shape[0]
        z_len = z.shape[0]
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(max(x_len, z_len, 2))
        grid = (triton.cdiv(x_len, BLOCK_SIZE),)
        _sub_clamp_isin_kernel[grid](
            x, y, z, out,
            x_len, z_len,
            self.min_value, self.max_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
