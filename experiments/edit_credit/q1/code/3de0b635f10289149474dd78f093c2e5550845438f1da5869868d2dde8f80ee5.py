import torch
import triton
import triton.language as tl


@triton.jit
def _sub_clamp_isin_kernel(X_ptr, Y_ptr, Z_ptr, OUT_ptr,
                           x_len, z_len,
                           min_val, max_val,
                           BLOCK_SIZE: tl.constexpr, Z_BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < x_len

    x = tl.load(X_ptr + offsets, mask=mask)
    y = tl.load(Y_ptr + offsets, mask=mask)
    diff = x - y
    diff = tl.maximum(tl.minimum(diff, max_val), min_val)

    # isin: check if diff[i] is in z
    # Accumulate as int (0/1), OR via max
    isin_acc = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    z_off = tl.arange(0, Z_BLOCK)
    for z_start in range(0, z_len, Z_BLOCK):
        z_mask = (z_start + z_off) < z_len
        z_vals = tl.load(Z_ptr + z_start + z_off, mask=z_mask, other=0.0)
        # diff: [BLOCK_SIZE], z_vals: [Z_BLOCK]
        # eq: [BLOCK_SIZE, Z_BLOCK]
        eq = ((diff[:, None] == z_vals[None, :]) & z_mask[None, :]).to(tl.int32)
        # reduce over axis 1 (z dimension) with max -> [BLOCK_SIZE]
        reduced = tl.max(eq, 1)
        isin_acc = tl.maximum(isin_acc, reduced)

    result = (isin_acc > 0).to(tl.int1)
    tl.store(OUT_ptr + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, min_value: float, max_value: float):
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        x_len = x.shape[0]
        z_len = z.shape[0]
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)

        BLOCK_SIZE = 256
        Z_BLOCK = triton.next_power_of_2(z_len)
        if Z_BLOCK < 1:
            Z_BLOCK = 1
        grid = (triton.cdiv(x_len, BLOCK_SIZE),)

        _sub_clamp_isin_kernel[grid](
            x, y, z, out,
            x_len, z_len,
            self.min_value, self.max_value,
            BLOCK_SIZE=BLOCK_SIZE, Z_BLOCK=Z_BLOCK,
        )
        return out
