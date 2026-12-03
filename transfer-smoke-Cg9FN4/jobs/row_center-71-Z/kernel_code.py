import torch
import triton
import triton.language as tl


@triton.jit
def _row_center_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    stride_xm,
    stride_xn,
    stride_om,
    stride_on,
    BLOCK_N: tl.constexpr,
):
    """
    Row-centering kernel: for each row, compute the mean and subtract it.
    x: (M, N) contiguous FP16
    out: (M, N) contiguous FP16
    """
    row_idx = tl.program_id(0)
    col_start = tl.program_id(1) * BLOCK_N

    # Compute the mean of the row
    # We need to sum over all N columns
    # Use a loop to accumulate the sum
    total = tl.zeros([BLOCK_N], dtype=tl.float32)
    for col_offset in range(0, N, BLOCK_N):
        cols = col_offset + tl.arange(0, BLOCK_N)
        mask = cols < N
        x_vals = tl.load(x_ptr + row_idx * stride_xm + cols * stride_xn, mask=mask, other=0.0)
        x_vals_f32 = x_vals.to(tl.float32)
        total += x_vals_f32

    # Reduce to get the sum
    row_sum = tl.sum(total, axis=0)
    row_mean = row_sum / N

    # Now subtract the mean and store
    for col_offset in range(0, N, BLOCK_N):
        cols = col_offset + tl.arange(0, BLOCK_N)
        mask = cols < N
        x_vals = tl.load(x_ptr + row_idx * stride_xm + cols * stride_xn, mask=mask, other=0.0)
        x_vals_f32 = x_vals.to(tl.float32)
        centered = x_vals_f32 - row_mean
        out_vals = centered.to(tl.float16)
        tl.store(out_ptr + row_idx * stride_om + cols * stride_on, out_vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dtype == torch.float16, "Input must be FP16"
        assert x.is_contiguous(), "Input must be contiguous"
        assert x.dim() == 2, "Input must be 2D"

        M, N = x.shape
        out = torch.empty_like(x)

        # Choose block size for columns
        BLOCK_N = 1024
        if N <= 256:
            BLOCK_N = 256
        elif N <= 512:
            BLOCK_N = 512
        elif N <= 1024:
            BLOCK_N = 1024
        elif N <= 2048:
            BLOCK_N = 2048
        else:
            BLOCK_N = 4096

        # Grid: (M, ceil(N / BLOCK_N))
        num_col_blocks = triton.cdiv(N, BLOCK_N)
        grid = (M, num_col_blocks)

        _row_center_kernel[grid](
            x,
            out,
            M,
            N,
            x.stride(0),
            x.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_N=BLOCK_N,
        )

        return out