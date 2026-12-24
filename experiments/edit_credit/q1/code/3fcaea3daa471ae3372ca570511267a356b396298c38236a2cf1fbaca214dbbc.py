import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_deg2rad_kernel(X_PTR, ISIN_VALS_PTR, DEG_VALS_PTR, ISIN_OUT_PTR, RAD_OUT_PTR,
                         X_NBYTES, ISIN_N, DEG_N,
                         BLOCK_X: tl.constexpr, BLOCK_ISIN: tl.constexpr, BLOCK_DEG: tl.constexpr):
    # Each program handles a tile of X for isin, and also computes deg2rad
    pid = tl.program_id(0)

    # --- isin part: compute whether each element of X is in ISIN_VALS ---
    # We process X in tiles. Total X elements = X_NBYTES (flattened)
    x_tile_start = pid * BLOCK_X
    x_offsets = x_tile_start + tl.arange(0, BLOCK_X)
    x_mask = x_offsets < X_NBYTES
    x_vals = tl.load(X_PTR + x_offsets, mask=x_mask, other=0.0)

    # Load isin values and check membership
    isin_offsets = tl.arange(0, BLOCK_ISIN)
    isin_mask_load = isin_offsets < ISIN_N
    isin_vals = tl.load(ISIN_VALS_PTR + isin_offsets, mask=isin_mask_load, other=float('inf'))

    # For each x_val, check if it equals any isin_val
    # Broadcast: x_vals[:, None] vs isin_vals[None, :]
    # Since BLOCK_X and BLOCK_ISIN are small, we can do elementwise compare
    # isin_result[x_i] = any(x_i == isin_vals[j] for j)
    # We'll do this by iterating over isin values
    isin_result = tl.zeros((BLOCK_X,), dtype=tl.int1)
    for j in tl.static_range(BLOCK_ISIN):
        iv = tl.load(ISIN_VALS_PTR + j, mask=(j < ISIN_N), other=float('inf'))
        isin_result = isin_result | (x_vals == iv)

    isin_out = isin_result.to(tl.float32)
    tl.store(ISIN_OUT_PTR + x_offsets, isin_out, mask=x_mask)

    # --- deg2rad part: only program 0 writes the radian output ---
    if pid == 0:
        deg_offsets = tl.arange(0, BLOCK_DEG)
        deg_mask = deg_offsets < DEG_N
        deg_vals = tl.load(DEG_VALS_PTR + deg_offsets, mask=deg_mask, other=0.0)
        # deg2rad: multiply by pi/180
        PI_180 = 0.017453292519943295769236907684886127132245262245262
        rad_vals = deg_vals * PI_180
        tl.store(RAD_OUT_PTR + deg_offsets, rad_vals, mask=deg_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, isin_values, degree_values):
        super().__init__()
        self.input_shape = input_shape
        self.isin_values = nn.Parameter(torch.tensor(isin_values).to(torch.float32))
        self.degree_values = nn.Parameter(torch.tensor(degree_values).to(torch.float32))

    def forward(self, x):
        x_flat = x.contiguous().view(-1)
        x_numel = x_flat.numel()
        isin_vals = self.isin_values
        deg_vals = self.degree_values
        isin_n = isin_vals.numel()
        deg_n = deg_vals.numel()

        isin_out = torch.empty(x_flat.shape, dtype=torch.float32, device=x.device)
        rad_out = torch.empty(deg_n, dtype=torch.float32, device=x.device)

        BLOCK_ISIN = triton.next_power_of_2(max(isin_n, 1))
        BLOCK_DEG = triton.next_power_of_2(max(deg_n, 1))
        BLOCK_X = 1024

        grid = (triton.cdiv(x_numel, BLOCK_X),)
        _isin_deg2rad_kernel[grid](
            x_flat, isin_vals, deg_vals, isin_out, rad_out,
            x_numel, isin_n, deg_n,
            BLOCK_X=BLOCK_X, BLOCK_ISIN=BLOCK_ISIN, BLOCK_DEG=BLOCK_DEG,
        )
        return rad_out
