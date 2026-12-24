import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, N, total, BLOCK_SIZE: tl.constexpr):
    # Each program handles one row m of x. Row m holds cols c >= m
    # (length cnt = N - m). They map to contiguous output indices
    # [out_start, out_start + cnt) where
    #   out_start = (N + 1) * m - (m * m - m) // 2
    # Only int32 arithmetic is used (addresses < 2**15).
    m = tl.program_id(0)
    cnt = N - m
    out_start = (N + 1) * m - (m * m - m) // 2

    off = tl.arange(0, BLOCK_SIZE)
    mask = off < cnt
    src = (m * N + m + off).to(tl.int64)
    val = tl.load(x_ptr + src, mask=mask)
    dst = (out_start + off).to(tl.int64)
    tl.store(out_ptr + dst, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        total = N * (N + 1) // 2
        out = torch.empty(total, dtype=x.dtype, device=x.device)
        if total == 0:
            return out
        BLOCK_SIZE = max(16, triton.next_power_of_2(N))
        grid = (M,)
        _triu_masked_select_kernel[grid](x, out, N, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
