import torch
import triton
import triton.language as tl


@triton.jit
def _log_flip_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    # Each program handles one output row.
    row = tl.program_id(0)
    in_row = M - 1 - row
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    # flip along dim 1: output col c <- input col (N-1-c)
    in_col = N - 1 - cols
    vals = tl.load(x_ptr + in_row * N + in_col, mask=mask)
    out = tl.log(vals)
    tl.store(out_ptr + row * N + cols, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(N)
        grid = (M,)
        _log_flip_kernel[grid](x, out, M, N, BLOCK=BLOCK)
        return out
