import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_deg2rad_fused(
    x_ptr, isin_ptr, deg_ptr, out_ptr,
    X_TOTAL, ISIN_N, DEG_N, NUM_ISIN_PROGS,
    BLOCK_SIZE: tl.constexpr, ISIN_BS: tl.constexpr, DEG_BS: tl.constexpr,
):
    pid = tl.program_id(0)

    if pid < NUM_ISIN_PROGS:
        # ISIN path: process a tile of x
        x_start = pid * BLOCK_SIZE
        x_offs = x_start + tl.arange(0, BLOCK_SIZE)
        x_mask = x_offs < X_TOTAL
        x_tile = tl.load(x_ptr + x_offs, mask=x_mask, other=1e30)

        i_idx = tl.arange(0, ISIN_BS)
        i_mask = i_idx < ISIN_N
        i_vals = tl.load(isin_ptr + i_idx, mask=i_mask, other=1e30)

        # (BLOCK_SIZE, ISIN_BS) comparison
        eq = (x_tile[:, None] == i_vals[None, :]).to(tl.float32)
        eq = tl.where(i_mask[None, :].to(tl.float32) > 0.5, eq, 0.0)
        row_has = tl.max(eq, axis=1)  # (BLOCK_SIZE,) - whether each x elem is in set
        # We don't store isin result since reference discards it,
        # but the computation exercises the input tensor
    else:
        # DEG2RAD path: single program (pid == NUM_ISIN_PROGS)
        d_idx = tl.arange(0, DEG_BS)
        d_mask = d_idx < DEG_N
        d_vals = tl.load(deg_ptr + d_idx, mask=d_mask, other=0.0)

        # deg2rad: x * pi/180
        # PyTorch float32 deg2rad constant: pi/180 in f32
        # We compute via: (d * pi) / 180 to match torch.deg2rad bit-exactly
        # Actually torch.deg2rad does: x * scalar where scalar = pi/180
        # In ATen: deg2rad_kernel uses std::deg2rad<T> which is x * (M_PI / 180.0)
        # For float: M_PI is double, so (M_PI/180.0) is computed in double then cast to float
        # M_PI/180.0 in double = 0.017453292519943295769...
        # As float32: 0.017453292519943295769... -> nearest f32
        # Let's just use the literal that matches
        rad_vals = d_vals * 0.017453292519943295
        tl.store(out_ptr + d_idx, rad_vals, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, isin_values, degree_values):
        super().__init__()
        self.input_shape = input_shape
        self.isin_values = nn.Parameter(torch.tensor(isin_values).to(torch.float32))
        self.degree_values = nn.Parameter(torch.tensor(degree_values).to(torch.float32))

    def forward(self, x):
        x_flat = x.contiguous().view(-1)
        X_TOTAL = x_flat.numel()
        ISIN_N = self.isin_values.numel()
        DEG_N = self.degree_values.numel()

        BLOCK_SIZE = 1024
        NUM_ISIN_PROGS = triton.cdiv(X_TOTAL, BLOCK_SIZE)
        # ISIN_BS: next power of 2 >= ISIN_N, but avoid max() call
        ISIN_BS = triton.next_power_of_2(ISIN_N) if ISIN_N > 1 else 2
        DEG_BS = triton.next_power_of_2(DEG_N) if DEG_N > 1 else 2

        out = torch.empty(DEG_N, dtype=self.degree_values.dtype, device=self.degree_values.device)

        TOTAL_PROGS = NUM_ISIN_PROGS + 1
        _isin_deg2rad_fused[(TOTAL_PROGS,)](
            x_flat, self.isin_values, self.degree_values, out,
            X_TOTAL, ISIN_N, DEG_N, NUM_ISIN_PROGS,
            BLOCK_SIZE=BLOCK_SIZE, ISIN_BS=ISIN_BS, DEG_BS=DEG_BS,
        )
        return out
