import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_kernel(X, Out, L,
                   BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < L
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(0, L):
        v = tl.load(X + pid * L + i, mask=(i < L), other=0.0).to(tl.float32)
        acc += v
        tl.store(Out + pid * L + i, acc - 1.0, mask=(i < L))


@triton.jit
def _cumsum_axis_kernel(X, Out, L, stride_row, stride_col,
                        BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * stride_row
    obase = Out + row * stride_row
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for c in range(0, L):
        col = c * stride_col
        v = tl.load(base + col, mask=(c < L), other=0.0).to(tl.float32)
        acc += v
        tl.store(obase + col, acc - 1.0, mask=(c < L))


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dim < 0:
            self.dim = x.dim() + self.dim
        if self.dim == 0:
            out = torch.empty_like(x, dtype=self.dtype)
            L = x.shape[0]
            BLOCK = triton.next_power_of_2(max(1, L))
            _cumsum_axis_kernel[(L,)](x, out, 1, x.stride(0), 1, BLOCK=BLOCK)
        else:
            row, L = x.shape
            out = torch.empty_like(x, dtype=self.dtype)
            BLOCK = triton.next_power_of_2(max(1, L))
            _cumsum_axis_kernel[(row,)](x, out, L, x.stride(0), x.stride(1), BLOCK=BLOCK)
        return out
