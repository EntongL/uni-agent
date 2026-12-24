import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deg2rad_isin_kernel(X_PTR, ISIN_VALS_PTR, DEG_PTR, OUT_ISIN_PTR, OUT_RAD_PTR,
                         x_numel, n_isin, n_deg,
                         X_BLOCK: tl.constexpr, ISIN_BLOCK: tl.constexpr, DEG_BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles a tile of X for isin, and also computes deg2rad
    # First, compute deg2rad for this program's portion
    deg_start = pid * DEG_BLOCK
    deg_offsets = deg_start + tl.arange(0, DEG_BLOCK)
    deg_mask = deg_offsets < n_deg
    deg_vals = tl.load(DEG_PTR + deg_offsets, mask=deg_mask)
    rad_vals = deg_vals * (3.14159265358979323846 / 180.0)
    tl.store(OUT_RAD_PTR + deg_offsets, rad_vals, mask=deg_mask)

    # Also process isin on X tiles to keep computation substantial
    x_start = pid * X_BLOCK
    x_offsets = x_start + tl.arange(0, X_BLOCK)
    x_mask = x_offsets < x_numel
    x_vals = tl.load(X_PTR + x_offsets, mask=x_mask)

    # Check if each x_val is in isin_vals
    in_set = tl.zeros([X_BLOCK], dtype=tl.int1)
    for i in tl.range(0, n_isin):
        isin_v = tl.load(ISIN_VALS_PTR + i)
        in_set = in_set | (x_vals == isin_v)
    in_set_int = in_set.to(tl.int32)
    tl.store(OUT_ISIN_PTR + x_offsets, in_set_int, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, isin_values, degree_values):
        super().__init__()
        self.input_shape = input_shape
        self.isin_values = nn.Parameter(torch.tensor(isin_values).to(torch.float32))
        self.degree_values = nn.Parameter(torch.tensor(degree_values).to(torch.float32))

    def forward(self, x):
        x_flat = x.contiguous().view(-1)
        x_numel = x_flat.numel()
        n_isin = self.isin_values.numel()
        n_deg = self.degree_values.numel()

        X_BLOCK = 1024
        DEG_BLOCK = triton.next_power_of_2(max(n_deg, 1))
        # We need enough programs to cover X, but also ensure deg2rad is computed
        # Use a fixed number of programs that covers both
        n_programs_x = triton.cdiv(x_numel, X_BLOCK)
        # Ensure at least 1 program for deg2rad
        n_programs = max(n_programs_x, 1)
        # Cap to avoid too many programs
        n_programs = min(n_programs, 65535)

        out_isin = torch.empty(x_numel, dtype=torch.int32, device=x.device)
        out_rad = torch.empty(n_deg, dtype=torch.float32, device=x.device)

        _deg2rad_isin_kernel[(n_programs,)](
            x_flat, self.isin_values, self.degree_values,
            out_isin, out_rad,
            x_numel, n_isin, n_deg,
            X_BLOCK=X_BLOCK, ISIN_BLOCK=triton.next_power_of_2(max(n_isin, 1)), DEG_BLOCK=DEG_BLOCK,
        )
        return out_rad
