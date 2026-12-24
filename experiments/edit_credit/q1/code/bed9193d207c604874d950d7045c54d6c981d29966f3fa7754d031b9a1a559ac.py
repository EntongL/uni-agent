import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, M, N, NUMROWS, BLOCK_SIZE: tl.constexpr):
    # Row m of x holds cols c >= m (length cnt = N - m). They map to the
    # contiguous output block [out_start, out_start + cnt) with
    #   out_start = (N + 1) * m - (m * m - m) // 2
    # Each program handles one row. Addresses are built as
    # (int64 scalar base) + (int32 arange offset) so no int32->int64 vector
    # cast is materialised (the BiSheng HIR frontend rejects that cast).
    # A single masked load and a single masked store are used per row.
    row_base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    off = tl.arange(0, BLOCK_SIZE)

    m = row_base
    while m < NUMROWS:
        cnt = N - m
        out_start = (N + 1) * m - (m * m - m) // 2

        src_base = m * (N + 1)
        dst_base = out_start
        mask = off < cnt

        val = tl.load(x_ptr + (src_base + off).to(tl.int64), mask=mask)
        tl.store(out_ptr + (dst_base + off).to(tl.int64), val, mask=mask)

        m = m + BLOCK_SIZE


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        # Number of elements selected by masked_select(x, triu(ones_like(x))
        # == 1), i.e. the count of kept (row, col) pairs in row-major order.
        a = N + 1
        b = N + 2
        c = N + 3
        total = (a * b * c) // 6 + (a * b * c) // 6 + a * b * N * (M - 1)
        out = torch.empty(total, dtype=x.dtype, device=x.device)
        if total == 0:
            return out
        BLOCK_SIZE = 256
        grid = (1,)
        _triu_masked_select_kernel[grid](x, out, M, N, M, BLOCK_SIZE=BLOCK_SIZE)
        return out
