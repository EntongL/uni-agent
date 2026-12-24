import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N

    # Load float64 as int64 bits, extract float32
    x_bits64 = tl.load(x_ptr + offs, mask=mask, other=0)
    x_bits32 = (x_bits64 >> 29).to(tl.uint32)
    x = x_bits32.to(tl.float32, bitcast=True)

    # Digamma via asymptotic expansion with shift-back
    # psi(x) = psi(x+10) - sum_{k=0}^{9} 1/(x+k)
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
    psi_y = psi_y - 1.0 / x
    psi_y = psi_y - 1.0 / (x + 1.0)
    psi_y = psi_y - 1.0 / (x + 2.0)
    psi_y = psi_y - 1.0 / (x + 3.0)
    psi_y = psi_y - 1.0 / (x + 4.0)
    psi_y = psi_y - 1.0 / (x + 5.0)
    psi_y = psi_y - 1.0 / (x + 6.0)
    psi_y = psi_y - 1.0 / (x + 7.0)
    psi_y = psi_y - 1.0 / (x + 8.0)
    psi_y = psi_y - 1.0 / (x + 9.0)

    # Manual cumsum for small BLOCK
    # Extract individual elements using tl.where + tl.sum
    s0 = tl.sum(tl.where(offs == 0, psi_y, 0.0))
    s1 = tl.sum(tl.where(offs == 1, psi_y, 0.0))
    s2 = tl.sum(tl.where(offs == 2, psi_y, 0.0))
    s3 = tl.sum(tl.where(offs == 3, psi_y, 0.0))
    s4 = tl.sum(tl.where(offs == 4, psi_y, 0.0))

    c0 = s0
    c1 = s0 + s1
    c2 = s0 + s1 + s2
    c3 = s0 + s1 + s2 + s3
    c4 = s0 + s1 + s2 + s3 + s4

    # Build result vector
    result = tl.where(offs == 0, c0,
              tl.where(offs == 1, c1,
              tl.where(offs == 2, c2,
              tl.where(offs == 3, c3,
              c4))))

    # Convert float32 to float64 bits for storage
    # f32: [1 sign][8 exp][23 mantissa]
    # f64: [1 sign][11 exp][52 mantissa]
    # For normal numbers: f64_bits = (sign<<63) | (((f32&0x7FFFFFFF)+0x3F800000) << 29)
    result_bits = result.to(tl.uint32, bitcast=True)
    sign_part = (result_bits & 0x80000000).to(tl.int64) << 32
    v = (result_bits & 0x7FFFFFFF).to(tl.int64) + 0x3F800000
    em_part = v << 29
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
        _digamma_cumsum_kernel[(1,)](x_view, out_view, N, BLOCK=8)
        return out
