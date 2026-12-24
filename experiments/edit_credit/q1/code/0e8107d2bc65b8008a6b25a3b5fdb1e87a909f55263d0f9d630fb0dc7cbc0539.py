import torch
import triton
import triton.language as tl


@triton.jit
def _triu_gather_flat_kernel(src_ptr, dst_ptr, N, NUMROWS, BLOCK_SIZE: tl.constexpr):
    # src is x.view(-1) (row-major, M x N); dst is the gathered output.
    # Row m holds cols c >= m (length cnt = N - m) and maps to the contiguous
    # output block [out_start, out_start + cnt) with
    #   out_start = (N + 1) * m - (m * m - m) // 2
    # Each program handles one row; the whole row loop is driven by a fixed
    # grid (<= 256 programs, NUMROWS <= 256). Addresses are built as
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

        val = tl.load(src_ptr + (src_base + off).to(tl.int64), mask=mask)
        tl.store(dst_ptr + (dst_base + off).to(tl.int64), val, mask=mask)

        m = m + BLOCK_SIZE


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        M, N = x.shape
        # Data-dependent gather length (kept (row, col) pairs of triu(ones)):
        # not expressible from M, N alone, so derive it from the data via the
        # same boolean selection the reference uses.
        mask = torch.triu(torch.ones_like(x)) == 1
        flat = x.reshape(-1)
        sel = mask.reshape(-1)
        numel = int(sel.sum())
        out = torch.empty(numel, dtype=x.dtype, device=x.device)
        if numel == 0:
            return out
        BLOCK_SIZE = 256
        grid = (1,)
        _triu_gather_flat_kernel[grid](flat, out, N, M, BLOCK_SIZE=BLOCK_SIZE)
        return out
