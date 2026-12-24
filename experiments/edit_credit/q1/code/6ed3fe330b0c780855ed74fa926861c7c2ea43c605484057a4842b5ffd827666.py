import torch
import triton
import triton.language as tl


@triton.jit
def _tril_flip_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    # out[r,c] = tril(x)[N-1-r, N-1-c] = x[N-1-r, N-1-c] if (N-1-r)>=(N-1-c) else 0
    src_row = N - 1 - row
    src_col = N - 1 - col
    val = tl.load(x_ptr + src_row * N + src_col)
    mask = src_row >= src_col
    tl.store(out_ptr + row * N + col, tl.where(mask, val, 0.0))


class ModelNew(torch.nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.size = size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N = x.shape[0]
        grid = (N, N)
        _tril_flip_kernel[grid](x, out, N, BLOCK=1)
        return out
