import torch
import triton
import triton.language as tl


@triton.jit
def _logsumexp_log_kernel(x_ptr, out_ptr,
                          ROWS, COLS,
                          BLOCK_COLS: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * COLS
    offs = tl.arange(0, BLOCK_COLS)
    mask = offs < COLS
    x = tl.load(base + offs, mask=mask)

    # logsumexp over cols
    m = tl.max(x, 0)
    # stabilized sumexp
    shifted = tl.exp(x - m)
    s = tl.sum(shifted, 0)
    lse = m + tl.log(s)
    result = tl.log(lse)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ROWS = x.shape[0]
        COLS = x.shape[1]
        out = torch.empty((ROWS,), device=x.device, dtype=x.dtype)
        BLOCK_COLS = triton.next_power_of_2(COLS)
        _logsumexp_log_kernel[(ROWS,)](x, out, ROWS, COLS, BLOCK_COLS=BLOCK_COLS)
        return out
