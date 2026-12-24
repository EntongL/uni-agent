import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sanitize_kernel(Ap, Bp, Cp,
                         iM, iN, iK,
                         aSb, aSm,
                         bSb, bSk,
                         cSb, cSm,
                         POS_CAP, NEG_CAP,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    tile_row = tl.program_id(0)
    tile_col = tl.program_id(1)
    batch_slot = tl.program_id(2)

    aBase = Ap + batch_slot * aSb
    bBase = Bp + batch_slot * bSb
    cBase = Cp + batch_slot * cSb

    rOff = tile_row * BM + tl.arange(0, BM)
    cOff = tile_col * BN + tl.arange(0, BN)
    kOff = tl.arange(0, BK)

    aPtr = aBase + rOff[:, None] * aSm + kOff[None, :]
    bPtr = bBase + kOff[:, None] * bSk + cOff[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(iK // BK):
        aV = tl.load(aPtr)
        bV = tl.load(bPtr)
        acc = tl.dot(aV, bV, acc)
        aPtr += BK
        bPtr += BK * bSk

    # nan_to_num: NaN->0, +inf->POS_CAP, -inf->NEG_CAP
    is_nan = (acc != acc)
    cleaned = tl.where(is_nan, 0.0, acc)
    inf_probe = cleaned * 0.0
    is_inf = (inf_probe != 0.0)
    is_posinf = is_inf & (cleaned > 0)
    is_neginf = is_inf & (cleaned < 0)
    sanitized = tl.where(is_posinf, POS_CAP, cleaned)
    sanitized = tl.where(is_neginf, NEG_CAP, sanitized)

    cPtr = cBase + rOff[:, None] * cSm + cOff[None, :]
    tl.store(cPtr, sanitized)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

    def forward(self, x, y):
        Bsz = x.shape[0]
        M = x.shape[1]
        K = x.shape[2]
        N = y.shape[2]

        out = torch.empty((Bsz, M, N), dtype=x.dtype, device=x.device)

        BM = 128
        BN = 128
        BK = 64

        grid = (M // BM, N // BN, Bsz)
        _bmm_sanitize_kernel[grid](
            x, y, out,
            M, N, K,
            M * K, K,
            K * N, N,
            M * N, N,
            3.4028234663852886e38, -3.4028234663852886e38,
            BM=BM, BN=BN, BK=BK,
        )
        return out
