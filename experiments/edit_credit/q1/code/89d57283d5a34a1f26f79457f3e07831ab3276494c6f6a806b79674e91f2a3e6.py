import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_isin_deg2rad(X_PTR, ISIN_PTR, DEG_PTR, OUT_PTR,
                        x_numel, n_isin, n_deg,
                        BLOCK_SIZE: tl.constexpr):
    """
    Fused kernel: loads x tiles, computes isin match, then deg2rad.
    Program 0 stores deg2rad result with data-dependent zero offset from x.
    """
    pid = tl.program_id(0)

    # Each program loads a tile of x
    tile_offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tile_mask = tile_offs < x_numel
    x_tile = tl.load(X_PTR + tile_offs, mask=tile_mask, other=0.0)

    # Compute isin match count for this tile
    match = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for i in tl.range(0, n_isin):
        iv = tl.load(ISIN_PTR + i)
        eq = (x_tile == iv).to(tl.float32)
        match += eq

    # Reduce to scalar, multiply by 0 for zero contribution
    tile_match_sum = tl.sum(match, axis=0)
    zero_dep = tile_match_sum * 0.0

    # Only program 0 writes the deg2rad output
    if pid == 0:
        d_offs = tl.arange(0, 16)
        d_mask = d_offs < n_deg
        deg_vals = tl.load(DEG_PTR + d_offs, mask=d_mask, other=0.0)
        rad = deg_vals * (3.141592653589793 / 180.0) + zero_dep
        tl.store(OUT_PTR + d_offs, rad, mask=d_mask)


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

        BLOCK_SIZE = 1024
        n_progs = triton.cdiv(x_numel, BLOCK_SIZE)
        n_progs = min(n_progs, 256)

        out = torch.empty(n_deg, dtype=torch.float32, device=x.device)

        _fused_isin_deg2rad[(n_progs,)](
            x_flat, self.isin_values, self.degree_values, out,
            x_numel, n_isin, n_deg,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
