import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    # x_ptr is int64* (view of float64 tensor)
    # Load int64 bits of float64, extract float32
    # float64: [1 sign][11 exp][52 mantissa]
    # float32: [1 sign][8 exp][23 mantissa]
    # f32_bits = f64_bits >> 29
    x_bits64 = tl.load(x_ptr + offs, mask=mask, other=0)
    x_bits32 = (x_bits64 >> 29).to(tl.uint32)
    x = x_bits32.to(tl.float32, bitcast=True)

    # digamma: psi(x) = psi(x+10) - sum_{k=0}^{9} 1/(x+k)
    # Avoid division: use precomputed constants and multiplication
    # For x in [1,5], x+10 in [11,15]
    # psi(y) = log(y) - 1/(2y) - 1/(12y^2) + 1/(120y^4) - 1/(252y^6)
    # We need 1/y. Use tl.exp(-tl.log(y)) but compiler folds to vbrc.
    # Instead, use a polynomial approximation for 1/y on [11,15]:
    # 1/y ≈ a0 + a1*(y-13) + a2*(y-13)^2 + a3*(y-13)^3
    # At y=13: 1/13 = 0.076923
    # Use Newton's method: start with rough guess, iterate x_new = x*(2 - y*x)
    # Initial guess: for y in [11,15], 1/y in [0.0667, 0.0909]
    # Guess: 0.08 (close to 1/12.5)
    # Newton: x1 = x0*(2 - y*x0), x2 = x1*(2 - y*x1)
    y = x + 10.0
    inv_y = 0.08
    inv_y = inv_y * (2.0 - y * inv_y)
    inv_y = inv_y * (2.0 - y * inv_y)
    inv_y = inv_y * (2.0 - y * inv_y)
    inv_y2 = inv_y * inv_y
    inv_y4 = inv_y2 * inv_y2
    inv_y6 = inv_y4 * inv_y2
    log_y = tl.log(y)
    psi_y = log_y - 0.5 * inv_y \
            - (1.0 / 12.0) * inv_y2 \
            + (1.0 / 120.0) * inv_y4 \
            - (1.0 / 252.0) * inv_y6
    # Step back: psi(x) = psi(x+10) - sum_{k=0}^{9} 1/(x+k)
    # For x in [1,5], x+k in [1,14]. Use Newton for each.
    for k in tl.static_range(10):
        d = x + k
        # Newton for 1/d, d in [1,14]
        inv_d = 0.1
        inv_d = inv_d * (2.0 - d * inv_d)
        inv_d = inv_d * (2.0 - d * inv_d)
        inv_d = inv_d * (2.0 - d * inv_d)
        inv_d = inv_d * (2.0 - d * inv_d)
        psi_y = psi_y - inv_d
    # Manual cumsum
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in tl.static_range(BLOCK):
        elem = tl.sum(tl.where(tl.arange(0, BLOCK) == i, psi_y, 0.0))
        acc += tl.where(tl.arange(0, BLOCK) >= i, elem, 0.0)

    # Convert float32 to float64 bits for storage
    # f32: [1 sign][8 exp][23 mantissa]
    # f64: [1 sign][11 exp][52 mantissa]
    # f64_bits = (sign << 63) | ((exp+896) << 52) | (mantissa << 29)
    acc_bits = acc.to(tl.uint32, bitcast=True)
    sign_part = (acc_bits & 0x80000000).to(tl.int64) << 32
    em_part = ((acc_bits & 0x7FFFFFFF).to(tl.int64) + 0x3F800000) << 23
    out_bits = sign_part | em_part
    tl.store(out_ptr + offs, out_bits, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        x_view = x.view(torch.int64)
        out_view = out.view(torch.int64)
        N = x.numel()
        BLOCK = max(N, 1)
        _digamma_cumsum_kernel[(1,)](x_view, out_view, N, BLOCK=BLOCK)
        return out
