import torch
import triton
import triton.language as tl


# Round-to-decimals + upper-triangular-mask (torch.triu with diagonal=k) over the
# last two dimensions of x. Each program handles one (matrix, row) pair and tiles
# across the columns. torch.round(x, decimals=d) == round_half_even(x*10^d)/10^d.
@triton.jit
def _round_triu_kernel(
    X, OUT,
    C,                # columns of the last matrix (contiguous inner stride)
    row_stride,       # element stride between consecutive rows of a matrix
    mat_stride,       # element stride between consecutive matrices (rows*R)
    Rtot,             # number of (matrix, row) lines = batch*R  (program axis)
    scale_pow,        # 10 ** rounding_decimals
    inv_scale_pow,    # 1 / (10 ** rounding_decimals)
    diag_k,           # diagonal offset k for triu (keep where col - row_in_mat >= k)
    R,                # rows per matrix (to recover row_in_mat from line id)
    BLOCK_C: tl.constexpr,
):
    line = tl.program_id(0).to(tl.int32)          # 0..Rtot-1
    mat = line // R                               # which matrix
    row_in_mat = line % R                         # row within that matrix

    base = mat * mat_stride + row_in_mat * row_stride

    c0 = tl.program_id(1) * BLOCK_C
    offs_c = c0 + tl.arange(0, BLOCK_C)
    cmask = offs_c < C

    xp = X + base + offs_c
    xval = tl.load(xp, mask=cmask)

    scaled = xval * scale_pow
    rr = tl.round(scaled)                          # round-half-to-even == torch.round
    rdiv = rr * inv_scale_pow

    keep = (offs_c - row_in_mat) >= diag_k
    out_val = tl.where(keep, rdiv, 0.0)

    op = OUT + base + offs_c
    tl.store(op, out_val, mask=cmask)


class ModelNew(torch.nn.Module):
    def __init__(self, rounding_decimals, lower_diagonal_elements):
        super().__init__()
        self.rounding_decimals = rounding_decimals
        self.lower_diagonal_elements = lower_diagonal_elements

    def forward(self, x):
        x = x.contiguous()
        shp = list(x.shape)
        ndim = x.dim()

        scale = 10.0 ** int(self.rounding_decimals)
        scale_pow = float(scale)
        inv_scale_pow = 1.0 / scale
        k = int(self.lower_diagonal_elements)

        if ndim <= 1:
            # Degenerate: no 2D matrix structure. triu on <2D keeps nothing below
            # the (single) diagonal logic; mirror torch by treating as 1xN / Nx1.
            # Reference get_inputs is 2D, so this path is defensive only.
            xf = x.reshape(1, -1) if ndim == 1 else x.reshape(1, 1, -1)
            return self._run(xf, shp, scale_pow, inv_scale_pow, k, force_2d=True).reshape(shp)

        R = shp[-2]
        C = shp[-1]
        row_stride = C                     # contiguous rows within a matrix
        mat_stride = R * C                 # contiguous matrices
        batch = x.numel() // (R * C)
        Rtot = batch * R

        xf = x.reshape(batch, R, C)
        out = torch.empty_like(xf)

        BLOCK_C = min(triton.next_power_of_2(max(C, 1)), 1024)
        ncb = triton.cdiv(C, BLOCK_C)
        grid = (Rtot, ncb)
        _round_triu_kernel[grid](
            xf, out, C, row_stride, mat_stride, Rtot,
            scale_pow, inv_scale_pow, k, R,
            BLOCK_C=BLOCK_C,
        )
        return out.reshape(shp)

    def _run(self, xf, shp, scale_pow, inv_scale_pow, k, force_2d=False):
        # Defensive helper not used by the 2D reference path.
        R = xf.shape[-2]
        C = xf.shape[-1]
        out = torch.empty_like(xf)
        xf3 = xf.reshape(-1, R, C) if xf.dim() == 2 else xf
        batch = xf3.shape[0]
        Rtot = batch * R
        BLOCK_C = min(triton.next_power_of_2(max(C, 1)), 1024)
        ncb = triton.cdiv(C, BLOCK_C)
        _round_triu_kernel[(Rtot, ncb)](
            xf3, out, C, C, R * C, Rtot,
            scale_pow, inv_scale_pow, k, R,
            BLOCK_C=BLOCK_C,
        )
        return out
