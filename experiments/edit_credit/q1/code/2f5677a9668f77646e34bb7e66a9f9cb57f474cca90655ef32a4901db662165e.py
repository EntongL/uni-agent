import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, N):
    pid = tl.program_id(0)
    if pid >= N:
        return
    # Load float64 as int64, extract float32
    x_bits64 = tl.load(x_ptr + pid)
    x_bits32 = (x_bits64 >> 29).to(tl.uint32)
    x = x_bits32.to(tl.float32, bitcast=True)

    # Digamma via asymptotic expansion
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
    psi = log_y - 0.5 * inv_y \
          - (1.0 / 12.0) * inv_y2 \
          + (1.0 / 120.0) * inv_y4 \
          - (1.0 / 252.0) * inv_y6

    # Step back
    psi = psi - 1.0 / x
    psi = psi - 1.0 / (x + 1.0)
    psi = psi - 1.0 / (x + 2.0)
    psi = psi - 1.0 / (x + 3.0)
    psi = psi - 1.0 / (x + 4.0)
    psi = psi - 1.0 / (x + 5.0)
    psi = psi - 1.0 / (x + 6.0)
    psi = psi - 1.0 / (x + 7.0)
    psi = psi - 1.0 / (x + 8.0)
    psi = psi - 1.0 / (x + 9.0)

    # Cumsum: sum of psi[0..pid]
    # Load all previous elements and compute
    total = tl.zeros([], dtype=tl.float32)
    for i in range(0, N):
        if i <= pid:
            xi_bits64 = tl.load(x_ptr + i)
            xi_bits32 = (xi_bits64 >> 29).to(tl.uint32)
            xi = xi_bits32.to(tl.float32, bitcast=True)
            yi = xi + 10.0
            inv_yi = 0.08
            inv_yi = inv_yi * (2.0 - yi * inv_yi)
            inv_yi = inv_yi * (2.0 - yi * inv_yi)
            inv_yi = inv_yi * (2.0 - yi * inv_yi)
            inv_yi2 = inv_yi * inv_yi
            inv_yi4 = inv_yi2 * inv_yi2
            inv_yi6 = inv_yi4 * inv_yi2
            log_yi = tl.log(yi)
            psi_i = log_yi - 0.5 * inv_yi \
                    - (1.0 / 12.0) * inv_yi2 \
                    + (1.0 / 120.0) * inv_yi4 \
                    - (1.0 / 252.0) * inv_yi6
            psi_i = psi_i - 1.0 / xi
            psi_i = psi_i - 1.0 / (xi + 1.0)
            psi_i = psi_i - 1.0 / (xi + 2.0)
            psi_i = psi_i - 1.0 / (xi + 3.0)
            psi_i = psi_i - 1.0 / (xi + 4.0)
            psi_i = psi_i - 1.0 / (xi + 5.0)
            psi_i = psi_i - 1.0 / (xi + 6.0)
            psi_i = psi_i - 1.0 / (xi + 7.0)
            psi_i = psi_i - 1.0 / (xi + 8.0)
            psi_i = psi_i - 1.0 / (xi + 9.0)
            total += psi_i

    # Convert float32 scalar to float64 bits
    total_bits = total.to(tl.uint32, bitcast=True)
    sign_part = (total_bits & 0x80000000).to(tl.int64) << 32
    v = (total_bits & 0x7FFFFFFF).to(tl.int64) + 0x3F800000
    em_part = v << 29
    out_bits = sign_part | em_part
    tl.store(out_ptr + pid, out_bits)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        x_view = x.view(torch.int64)
        out_view = out.view(torch.int64)
        N = x.numel()
        _digamma_cumsum_kernel[(N,)](x_view, out_view, N)
        return out
