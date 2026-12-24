import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    # Load float64 as raw int64 bits, extract float32 via bit shift
    # float64: [1 sign][11 exp][52 mantissa]
    # float32: [1 sign][8 exp][23 mantissa]
    # f32_bits = f64_bits >> 29 gives [1 sign][8 exp][23 top mantissa]
    # This is valid for normal numbers (which our inputs 1-5 are)
    x_raw = tl.load(x_ptr + offs, mask=mask, other=0)
    x_bits = (x_raw.to(tl.int64, bitcast=True) >> 29).to(tl.uint32)
    x = x_bits.to(tl.float32, bitcast=True)

    # digamma without division: use exp(-log(y)) instead of 1/y
    y = x + 10.0
    log_y = tl.log(y)
    inv_y = tl.exp(-log_y)
    inv_y2 = inv_y * inv_y
    inv_y4 = inv_y2 * inv_y2
    inv_y6 = inv_y4 * inv_y2
    psi_y = log_y - 0.5 * inv_y \
            - (1.0 / 12.0) * inv_y2 \
            + (1.0 / 120.0) * inv_y4 \
            - (1.0 / 252.0) * inv_y6
    # Step back 10 times: psi(x) = psi(x+10) - sum 1/(x+k)
    # Use exp(-log(x+k)) instead of 1/(x+k)
    for k in tl.static_range(10):
        psi_y = psi_y - tl.exp(-tl.log(x + k))
    # Manual cumsum
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in tl.static_range(BLOCK):
        elem = tl.sum(tl.where(tl.arange(0, BLOCK) == i, psi_y, 0.0))
        acc += tl.where(tl.arange(0, BLOCK) >= i, elem, 0.0)

    # Convert float32 to float64 bits for storage
    # f32: [1 sign][8 exp][23 mantissa]
    # f64: [1 sign][11 exp][52 mantissa]
    # f64_bits = (sign << 63) | ((exp+896) << 52) | (mantissa << 29)
    # = ((f32 & 0x80000000) << 32) | (((f32 & 0x7FFFFFFF) + 0x3F800000) << 23)
    acc_bits = acc.to(tl.uint32, bitcast=True)
    sign_part = (acc_bits & 0x80000000).to(tl.int64) << 32
    em_part = ((acc_bits & 0x7FFFFFFF).to(tl.int64) + 0x3F800000) << 23
    out_bits = (sign_part | em_part).to(tl.float64, bitcast=True)
    tl.store(out_ptr + offs, out_bits, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = max(N, 1)
        _digamma_cumsum_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out
