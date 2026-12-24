import torch
import triton
import triton.language as tl


@triton.jit
def _tri_round_triu_kernel(
    x_ptr,          # *fp32  contiguous row-major [M, N]
    out_ptr,        # *fp32  contiguous row-major [M, N]
    M,
    N,
    diagonal,       # int: torch.triu diagonal k (kept where col-row >= k)
    SHIFT,          # fp32 scalar = 10**|decimals| (>= 1, exactly representable)
    NEG_DEC: tl.constexpr,   # True if decimals < 0
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = rm < M
    mask_n = cn < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    ptrs = x_ptr + rm[:, None] * N + cn[None, :]
    x = tl.load(ptrs, mask=mask2d, other=0.0)

    # ---- torch.round(x, decimals=d)  (round-half-to-even), fp32 exact ----
    # shift = 10**|d|
    if NEG_DEC:
        shifted = x / SHIFT            # d<0 : x / 10^(-d)
    else:
        shifted = x * SHIFT            # d>=0: x * 10^d

    fl = tl.floor(shifted)
    frac = shifted - fl
    # round half to even (banker's), matching torch.round
    lo_even = ((fl.to(tl.int32) & 1) == 0)
    round_up = (frac > 0.5) | ((frac == 0.5) & (~lo_even))
    r = tl.where(round_up, fl + 1.0, fl)

    if NEG_DEC:
        rounded = r * SHIFT            # d<0 : * 10^(-d)
    else:
        rounded = r / SHIFT            # d>=0: / 10^d

    # ---- torch.triu(x, diagonal=k): keep where (col - row) >= k ----
    keep = (cn[None, :] - rm[:, None]) >= diagonal
    out = tl.where(keep & mask2d, rounded, 0.0)

    optrs = out_ptr + rm[:, None] * N + cn[None, :]
    tl.store(optrs, out, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, rounding_decimals, lower_diagonal_elements):
        super().__init__()
        self.rounding_decimals = int(rounding_decimals)
        self.lower_diagonal_elements = int(lower_diagonal_elements)

    def forward(self, x):
        x = x.contiguous()
        orig_dtype = x.dtype
        comp = x.float()               # fp32 compute (randn input is already fp32)
        M, N = (int(x.shape[0]), int(x.shape[1]))

        dec = self.rounding_decimals
        ad = abs(dec)
        # 10**ad exactly representable in fp32 for the realistic |dec| range
        SHIFT = float(10.0) ** ad
        neg_dec = dec < 0

        out_f = torch.empty((M, N), device=x.device, dtype=torch.float32)

        # tile block sized to cover small dims fully; guard grid <= 65535
        BM = 32
        BN = 32
        gm = triton.cdiv(M, BM)
        gn = triton.cdiv(N, BN)
        # shrink block dims if the resulting grid would exceed the 65535 program cap
        while (gm * gn) > 65535 and (BM > 1 or BN > 1):
            if BM >= BN and BM > 1:
                BM = max(1, BM // 2)
                gm = triton.cdiv(M, BM)
            elif BN > 1:
                BN = max(1, BN // 2)
                gn = triton.cdiv(N, BN)
            else:
                break

        _tri_round_triu_kernel[(gm, gn)](
            comp, out_f, M, N,
            self.lower_diagonal_elements,
            SHIFT,
            NEG_DEC=neg_dec,
            BLOCK_M=BM,
            BLOCK_N=BN,
        )
        return out_f.to(orig_dtype)
