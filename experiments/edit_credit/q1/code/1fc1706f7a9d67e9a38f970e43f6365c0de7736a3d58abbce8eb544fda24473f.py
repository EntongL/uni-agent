import torch
import triton
import triton.language as tl


@triton.jit
def _round_triu_f32(
    x_ptr,          # *fp32 contiguous row-major [M, N]
    out_ptr,        # *fp32 contiguous row-major [M, N]
    M,
    N,
    diag_k,         # int: torch.triu diagonal (keep where col-row >= k)
    SHIFT,          # fp32 scalar = 10**|decimals|  (>= 1, exactly representable)
    NEG_DEC: tl.constexpr,   # True when decimals < 0
    BLK: tl.constexpr,       # square tile edge
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLK + tl.arange(0, BLK)
    cn = pid_n * BLK + tl.arange(0, BLK)

    mrow = rm < M
    mcol = cn < N
    m2 = mrow[:, None] & mcol[None, :]

    base = rm[:, None] * N + cn[None, :]
    x = tl.load(x_ptr + base, mask=m2, other=0.0)

    # torch.round(x, decimals=d): round-half-to-even, fp32-exact reconstruction.
    #   d >= 0 : r = rhe(x * 10**d) ;  y = r / 10**d
    #   d <  0 : r = rhe(x / 10**(-d)) ; y = r * 10**(-d)
    if NEG_DEC:
        sh = x / SHIFT
    else:
        sh = x * SHIFT

    fl = tl.floor(sh)
    fr = sh - fl
    lo_even = ((fl.to(tl.int32) & 1) == 0)
    up = (fr > 0.5) | ((fr == 0.5) & (~lo_even))
    rr = tl.where(up, fl + 1.0, fl)

    if NEG_DEC:
        rounded = rr * SHIFT
    else:
        rounded = rr / SHIFT

    keep = (cn[None, :] - rm[:, None]) >= diag_k
    val = tl.where(keep & m2, rounded, 0.0)

    tl.store(out_ptr + base, val, mask=m2)


class ModelNew(torch.nn.Module):
    def __init__(self, rounding_decimals, lower_diagonal_elements):
        super().__init__()
        self.rounding_decimals = int(rounding_decimals)
        self.lower_diagonal_elements = int(lower_diagonal_elements)

    def forward(self, x):
        xc = x.contiguous()
        od = xc.dtype
        comp = xc.float()                      # fp32 compute path
        M = int(xc.shape[0])
        N = int(xc.shape[1])

        dec = self.rounding_decimals
        if dec < 0:
            ad = -dec
            neg_dec = True
        else:
            ad = dec
            neg_dec = False
        SHIFT = float(10.0) ** ad

        out_f = torch.empty((M, N), device=xc.device, dtype=torch.float32)

        # fixed square tile; BLK chosen so both dims of the small bench tile are covered.
        BLK = 16
        gm = (M + BLK - 1) // BLK
        gn = (N + BLK - 1) // BLK

        _round_triu_f32[(gm, gn)](
            comp, out_f, M, N,
            self.lower_diagonal_elements,
            SHIFT,
            NEG_DEC=neg_dec,
            BLK=BLK,
        )
        return out_f.to(od)
