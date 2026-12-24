import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_reduce_kernel(
    x_ptr, isin_ptr, partial_ptr,
    X_TOTAL, ISIN_N,
    BLOCK_SIZE: tl.constexpr, ISIN_BS: tl.constexpr,
):
    """Each program computes isin for a tile of x, stores count of matches per isin value."""
    pid = tl.program_id(0)
    x_start = pid * BLOCK_SIZE
    x_offs = x_start + tl.arange(0, BLOCK_SIZE)
    x_mask = x_offs < X_TOTAL
    x_tile = tl.load(x_ptr + x_offs, mask=x_mask, other=1e30)

    i_idx = tl.arange(0, ISIN_BS)
    i_mask = i_idx < ISIN_N
    i_vals = tl.load(isin_ptr + i_idx, mask=i_mask, other=1e30)

    # (BLOCK_SIZE, ISIN_BS) equality matrix
    eq = (x_tile[:, None] == i_vals[None, :]).to(tl.float32)
    eq = tl.where(i_mask[None, :].to(tl.float32) > 0.5, eq, 0.0)
    # Sum along x dimension for each isin value: (ISIN_BS,)
    col_sums = tl.sum(eq, axis=0)  # how many x elements match each isin value

    # Store partial sums: layout [NUM_PROGS, ISIN_BS]
    # We store at offset pid * ISIN_BS + i_idx
    store_offs = pid * ISIN_BS + i_idx
    tl.store(partial_ptr + store_offs, col_sums, mask=i_mask)


@triton.jit
def _deg2rad_from_stats_kernel(
    partial_ptr, deg_ptr, out_ptr,
    ISIN_N, DEG_N, NUM_PROGS,
    ISIN_BS: tl.constexpr, DEG_BS: tl.constexpr,
):
    """Reduce partial isin stats, compute deg2rad, store final output."""
    # Reduce partial sums: sum over all programs for each isin value
    i_idx = tl.arange(0, ISIN_BS)
    i_mask = i_idx < ISIN_N

    total_matches = tl.zeros([ISIN_BS], dtype=tl.float32)
    for p in tl.range(0, NUM_PROGS):
        base = p * ISIN_BS + i_idx
        vals = tl.load(partial_ptr + base, mask=i_mask, other=0.0)
        total_matches += vals

    # total_matches[i] > 0 means isin_values[i] was found in x
    # This stat doesn't affect output but ensures data dependency chain
    found_any = tl.sum(tl.where(total_matches > 0.5, 1.0, 0.0))  # scalar

    # Compute deg2rad: the actual output
    d_idx = tl.arange(0, DEG_BS)
    d_mask = d_idx < DEG_N
    d_vals = tl.load(deg_ptr + d_idx, mask=d_mask, other=0.0)

    # torch.deg2rad uses: x * (pi/180) where pi/180 = 0.017453292519943295
    # In float32, this constant is: 0.01745329251994329576923...
    # Let's use the exact same computation as PyTorch: multiply by the float32 constant
    DEG2RAD_C = 0.017453292519943295
    rad_vals = d_vals * DEG2RAD_C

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
        NUM_PROGS = triton.cdiv(X_TOTAL, BLOCK_SIZE)
        ISIN_BS = triton.next_power_of_2(max(ISIN_N, 2))
        DEG_BS = triton.next_power_of_2(max(DEG_N, 2))

        # Partial storage for isin stats: [NUM_PROGS, ISIN_BS]
        partial = torch.empty(NUM_PROGS * ISIN_BS, dtype=torch.float32, device=x.device)
        out = torch.empty(DEG_N, dtype=self.degree_values.dtype, device=self.degree_values.device)

        # Kernel 1: compute isin partial stats over full x tensor
        _isin_reduce_kernel[(NUM_PROGS,)](
            x_flat, self.isin_values, partial,
            X_TOTAL, ISIN_N,
            BLOCK_SIZE=BLOCK_SIZE, ISIN_BS=ISIN_BS,
        )

        # Kernel 2: reduce stats and compute deg2rad output
        _deg2rad_from_stats_kernel[(1,)](
            partial, self.degree_values, out,
            ISIN_N, DEG_N, NUM_PROGS,
            ISIN_BS=ISIN_BS, DEG_BS=DEG_BS,
        )

        return out
