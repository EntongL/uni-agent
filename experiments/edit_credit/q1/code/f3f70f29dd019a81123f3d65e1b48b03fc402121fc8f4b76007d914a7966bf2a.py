import torch
import triton
import triton.language as tl


@triton.jit
def _sub_clamp_isin_kernel(X_ptr, Y_ptr, Z_ptr, OUT_ptr,
                           x_len, z_len, z_num_blocks,
                           min_val, max_val,
                           BLOCK_X: tl.constexpr, BLOCK_Z: tl.constexpr):
    pid = tl.program_id(0)
    x_start = pid * BLOCK_X
    x_idx = x_start + tl.arange(0, BLOCK_X)
    x_valid = x_idx < x_len

    xv = tl.load(X_ptr + x_idx, mask=x_valid, other=0.0)
    yv = tl.load(Y_ptr + x_idx, mask=x_valid, other=0.0)

    diff = xv - yv
    clamped = tl.where(diff < min_val, min_val, tl.where(diff > max_val, max_val, diff))

    # isin: for each clamped element, check membership in z
    found = tl.zeros((BLOCK_X,), dtype=tl.int32)
    z_idx_base = tl.arange(0, BLOCK_Z)
    for zb in range(z_num_blocks):
        z_idx = zb * BLOCK_Z + z_idx_base
        z_valid = z_idx < z_len
        zv = tl.load(Z_ptr + z_idx, mask=z_valid, other=0.0)
        # elementwise equality: [BLOCK_X, BLOCK_Z]
        eq = (clamped[:, None] == zv[None, :]) & z_valid[None, :]
        row_hit = tl.max(eq.to(tl.int32), axis=1)
        found = found | row_hit

    out_bool = (found > 0)
    tl.store(OUT_ptr + x_idx, out_bool, mask=x_valid)


class ModelNew(torch.nn.Module):
    def __init__(self, min_value: float, max_value: float):
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_1d = x.contiguous().reshape(-1)
        y_1d = y.contiguous().reshape(-1)
        z_1d = z.contiguous().reshape(-1)
        x_n = x_1d.numel()
        z_n = z_1d.numel()

        out = torch.empty((x_n,), dtype=torch.bool, device=x.device)

        BLOCK_X = 64
        BLOCK_Z = max(triton.next_power_of_2(z_n), 2)
        z_num_blocks = triton.cdiv(z_n, BLOCK_Z)

        num_programs = triton.cdiv(x_n, BLOCK_X)
        _sub_clamp_isin_kernel[(num_programs,)](
            x_1d, y_1d, z_1d, out,
            x_n, z_n, z_num_blocks,
            self.min_value, self.max_value,
            BLOCK_X=BLOCK_X, BLOCK_Z=BLOCK_Z,
        )
        return out.reshape(orig_shape)
