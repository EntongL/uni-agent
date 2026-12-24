import torch
import triton
import triton.language as tl


@triton.jit
def _round_tri_kernel(X, Out, M, N, diag, scale_inv, SCALE, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)  # one program per row; loop over column tiles
    offs0 = tl.arange(0, BLOCK_SIZE)
    for cbase in range(0, N, BLOCK_SIZE):
        cols = cbase + offs0
        cmask = cols < N
        xp = X + row * N + cols
        xv = tl.load(xp, mask=cmask, other=0.0)
        # round-half-to-even of (xv * SCALE), then scale back: torch.round(xv, decimals)
        scaled = xv * SCALE
        fl = tl.floor(scaled)
        frac = scaled - fl
        up = fl + 1.0
        gt = frac > 0.5
        eq = (frac == 0.5)
        fl_even = (fl == tl.floor(fl * 0.5) * 2.0)  # fl even when fl/2 integral
        pick_up = gt | (eq & (~fl_even))
        r_int = tl.where(pick_up, up, fl)
        rounded = r_int * scale_inv
        # triu: keep element where col >= row + diag, else 0
        keep = (cols >= row + diag) & cmask
        val = tl.where(keep, rounded, 0.0)
        op = Out + row * N + cols
        tl.store(op, val, mask=cmask)


class ModelNew(torch.nn.Module):
    def __init__(self, rounding_decimals, lower_diagonal_elements):
        super().__init__()
        self.rounding_decimals = rounding_decimals
        self.lower_diagonal_elements = lower_diagonal_elements

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape[0], x.shape[1]
        decimals = int(self.rounding_decimals)
        diag = int(self.lower_diagonal_elements)
        scale = 10.0 ** decimals
        scale_inv = 1.0 / scale
        BLOCK_SIZE = 32
        grid = (M,)
        _round_tri_kernel[grid](x, out, M, N, diag, scale_inv, scale, BLOCK_SIZE=BLOCK_SIZE)
        return out
