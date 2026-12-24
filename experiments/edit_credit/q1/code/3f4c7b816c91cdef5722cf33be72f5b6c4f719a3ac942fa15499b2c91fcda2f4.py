import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_1d_kernel(X, Out,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = X + pid
    obase = Out + pid
    acc = 0.0
    for i in range(0, BLOCK):
        v = tl.load(base + i).to(tl.float32)
        acc += v
        tl.store(obase + i, acc - 1.0)


@triton.jit
def _cumsum_row_kernel(X, Out, N, row_stride, col_stride,
                       BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * row_stride
    obase = Out + row * row_stride
    acc = 0.0
    for c in range(0, N):
        col = c * col_stride
        v = tl.load(base + col).to(tl.float32)
        acc += v
        tl.store(obase + col, acc - 1.0)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        if self.dim < 0:
            self.dim = x.dim() + self.dim
        if self.dim == 0:
            out = torch.empty_like(x, dtype=self.dtype)
            L = x.shape[0]
            _cumsum_1d_kernel[(L,)](x, out, BLOCK=1)
        else:
            row, N = x.shape
            out = torch.empty_like(x, dtype=self.dtype)
            _cumsum_row_kernel[(row,)](x, out, N, x.stride(0), x.stride(1), BLOCK=1)
        return out
