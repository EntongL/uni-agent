import torch
import triton
import triton.language as tl


@triton.jit
def _any_polar_fused_kernel(
    x_ptr, out_f32_ptr,
    M, N,
    BLOCK_N: tl.constexpr,
):
    """
    Fused kernel: for each row, compute torch.any(x, dim=1) then torch.polar(r, r).
    torch.any on float: any non-zero element -> True (1.0), else False (0.0)
    torch.polar(r, theta) = r * exp(i*theta) = r*cos(theta) + i*r*sin(theta)
    Here r == theta == any_result (0.0 or 1.0)
    """
    row = tl.program_id(0)
    row_base = x_ptr + row * N

    # Reduce over the row to find if any element is non-zero
    # We accumulate the OR of (val != 0) across the whole row
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for blk_start in range(0, N, BLOCK_N):
        cols = blk_start + tl.arange(0, BLOCK_N)
        mask = cols < N
        vals = tl.load(row_base + cols, mask=mask, other=0.0)
        # Mark non-zero as 1.0
        nz = tl.where(vals != 0.0, 1.0, 0.0)
        acc = tl.maximum(acc, nz)

    # Reduce to scalar: max over the block gives us any
    any_scalar = tl.max(acc, axis=0)  # 0.0 or 1.0

    # Now compute polar(any_scalar, any_scalar)
    # polar(r, theta) = r * cos(theta) + i * r * sin(theta)
    r = any_scalar
    theta = any_scalar
    c = tl.cos(theta)
    s = tl.sin(theta)
    real_part = r * c
    imag_part = r * s

    # Store into float32 view of complex64: [re0, im0, re1, im1, ...]
    tl.store(out_f32_ptr + 2 * row, real_part)
    tl.store(out_f32_ptr + 2 * row + 1, imag_part)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, tensor_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.tensor_size = tensor_size

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M,), dtype=torch.complex64, device=x.device)
        out_f32 = out.view(torch.float32)  # shape (2*M,)
        BLOCK_N = triton.next_power_of_2(N)
        if BLOCK_N > 4096:
            BLOCK_N = 4096
        _any_polar_fused_kernel[(M,)](x, out_f32, M, N, BLOCK_N=BLOCK_N)
        return out
