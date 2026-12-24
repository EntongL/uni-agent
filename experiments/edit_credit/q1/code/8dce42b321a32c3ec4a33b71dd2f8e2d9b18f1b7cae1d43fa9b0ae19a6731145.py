import torch
import triton
import triton.language as tl


# torch.round(x, decimals=d) is implemented by PyTorch as:  round(x * 10**d) / 10**d
# where round is IEEE round-half-to-even (nearbyint).  torch.triu(x, diagonal=k)
# keeps element (i, j) when  j - i >= k  and zeroes the rest.
#
# We replicate both exactly in fp32 over the LAST TWO dims of x, tiling columns.
# Each program handles one (matrix, row) line and a BLOCK_C column tile.
@triton.jit
def _rhe(v):
    # round-half-to-even for an fp value v (values here are modest-magnitude)
    fl = tl.floor(v)                 # greatest integer <= v (exact for |v| < 2^24)
    frac = v - fl                    # in [0, 1); exactly 0.5 at representable ties
    gt = frac > 0.5
    tie = (frac == 0.5)
    nt = tl.where(gt, fl + 1.0, fl)  # non-tie nearest
    flabs = tl.abs(fl)
    fl_even = (flabs == tl.floor(flabs * 0.5) * 2.0)
    tie_res = tl.where(fl_even, fl, fl + 1.0)
    return tl.where(tie, tie_res, nt)


@triton.jit
def _round_triu_kernel(
    X, OUT,
    C,                 # columns of the last matrix (contiguous inner stride)
    row_stride,        # element stride between consecutive rows of one matrix
    mat_stride,        # element stride between consecutive matrices (= R*C)
    scale_pow,         # 10 ** rounding_decimals  (fp scalar)
    diag_k,            # triu diagonal offset k
    R,                 # rows per matrix (recover row_in_mat from flat line id)
    BLOCK_C: tl.constexpr,
):
    line = tl.program_id(0).to(tl.int32)     # 0 .. (batch*R)-1
    mat = line // R
    row_in_mat = line % R

    base = mat * mat_stride + row_in_mat * row_stride

    c0 = tl.program_id(1).to(tl.int32) * BLOCK_C
    offs_c = c0 + tl.arange(0, BLOCK_C)
    cmask = offs_c < C

    xval = tl.load(X + base + offs_c, mask=cmask)

    scaled = xval * scale_pow                 # fp32 mul by 10**d  (== PyTorch .mul(factor))
    rr = _rhe(scaled)                         # IEEE round-half-to-even
    rdiv = rr / scale_pow                     # fp32 div by 10**d  (== PyTorch .div(factor))

    keep = (offs_c - row_in_mat) >= diag_k
    out_val = tl.where(keep, rdiv, 0.0)

    tl.store(OUT + base + offs_c, out_val, mask=cmask)


class ModelNew(torch.nn.Module):
    def __init__(self, rounding_decimals, lower_diagonal_elements):
        super().__init__()
        self.rounding_decimals = rounding_decimals
        self.lower_diagonal_elements = lower_diagonal_elements

    def forward(self, x):
        x = x.contiguous()
        shp = list(x.shape)
        ndim = x.dim()

        d = int(self.rounding_decimals)
        k = int(self.lower_diagonal_elements)
        factor = float(10.0 ** d)             # exactly representable for sane d

        # Reference get_inputs is a single 2-D (R, C) matrix.  Support the general
        # (..., R, C) last-two-dim case; collapse any leading batch dims.
        if ndim < 2:
            # Defensive only (reference is 2-D).  Promote to a 1xN row matrix so the
            # triu/round path still runs through Triton; single element row keeps all.
            x2 = x.reshape(1, -1)             # (1, N)
            R = 1
            C = x2.shape[1]
            batch = 1
        else:
            R = shp[-2]
            C = shp[-1]
            batch = x.numel() // (R * C)
            x2 = x.reshape(batch, R, C)

        out = torch.empty_like(x2)

        Rtot = batch * R
        row_stride = C
        mat_stride = R * C

        BLOCK_C = min(triton.next_power_of_2(max(int(C), 1)), 1024)
        ncb = triton.cdiv(int(C), BLOCK_C)
        grid = (int(Rtot), int(ncb))
        _round_triu_kernel[grid](
            x2, out, int(C), row_stride, mat_stride,
            factor, k, int(R),
            BLOCK_C=BLOCK_C,
        )

        if ndim < 2:
            return out.reshape(shp)
        return out.reshape(shp)
