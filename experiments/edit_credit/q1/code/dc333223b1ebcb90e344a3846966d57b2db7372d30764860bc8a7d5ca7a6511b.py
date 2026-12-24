import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_kernel(
    x_ptr, isin_ptr, isin_out_ptr,
    X_TOTAL, ISIN_N,
    X_BLOCK_SIZE: tl.constexpr, ISIN_BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    x_start = pid * X_BLOCK_SIZE
    x_offs = x_start + tl.arange(0, X_BLOCK_SIZE)
    x_mask = x_offs < X_TOTAL
    x_tile = tl.load(x_ptr + x_offs, mask=x_mask, other=999999.0)

    i_offs = tl.arange(0, ISIN_BLOCK_SIZE)
    i_mask = i_offs < ISIN_N
    i_vals = tl.load(isin_ptr + i_offs, mask=i_mask, other=999999.0)

    eq_matrix = (x_tile[:, None] == i_vals[None, :])
    eq_masked = tl.where(i_mask[None, :].to(tl.float32) > 0, eq_matrix.to(tl.float32), 0.0)
    isin_result = (tl.max(eq_masked, axis=1) > 0.5)
    tl.store(isin_out_ptr + x_offs, isin_result, mask=x_mask)


@triton.jit
def _deg2rad_kernel(
    deg_ptr, rad_out_ptr, DEG_N,
    DEG_BLOCK_SIZE: tl.constexpr,
):
    d_offs = tl.arange(0, DEG_BLOCK_SIZE)
    d_mask = d_offs < DEG_N
    d_vals = tl.load(deg_ptr + d_offs, mask=d_mask, other=0.0)

    # deg2rad: multiply by pi/180
    # pi/180 = 0.017453292519943295769...
    # Compute as: (deg / 180) * pi, using separate ops
    inv180 = 0.0055555555555555555  # 1/180
    pi_val = 3.141592653589793
    frac = d_vals * inv180
    rad_vals = frac * pi_val
    tl.store(rad_out_ptr + d_offs, rad_vals, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, isin_values, degree_values):
        super().__init__()
        self.input_shape = input_shape
        self.isin_values = nn.Parameter(torch.tensor(isin_values).to(torch.float32))
        self.degree_values = nn.Parameter(torch.tensor(degree_values).to(torch.float32))

    def forward(self, x):
        x_contig = x.contiguous()
        x_flat = x_contig.view(-1)
        X_TOTAL = x_flat.numel()
        ISIN_N = self.isin_values.numel()
        DEG_N = self.degree_values.numel()

        X_BLOCK_SIZE = 256
        NUM_X_PROGS = triton.cdiv(X_TOTAL, X_BLOCK_SIZE)
        ISIN_BLOCK_SIZE = triton.next_power_of_2(max(ISIN_N, 2))
        DEG_BLOCK_SIZE = triton.next_power_of_2(max(DEG_N, 2))

        isin_out = torch.empty(X_TOTAL, dtype=torch.bool, device=x.device)
        rad_out = torch.empty(DEG_N, dtype=self.degree_values.dtype, device=self.degree_values.device)

        _isin_kernel[(NUM_X_PROGS,)](
            x_flat, self.isin_values, isin_out,
            X_TOTAL, ISIN_N,
            X_BLOCK_SIZE=X_BLOCK_SIZE,
            ISIN_BLOCK_SIZE=ISIN_BLOCK_SIZE,
        )
        _deg2rad_kernel[(1,)](
            self.degree_values, rad_out, DEG_N,
            DEG_BLOCK_SIZE=DEG_BLOCK_SIZE,
        )
        return rad_out
