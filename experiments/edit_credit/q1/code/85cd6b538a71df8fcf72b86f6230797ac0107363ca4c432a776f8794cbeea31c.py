import torch
import triton
import triton.language as tl


@triton.jit
def _abs_prod_kernel(x_ptr, out_ptr, M, N, dim, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    if dim == 0:
        # product over rows for each column
        pid = tl.program_id(0)
        col = pid
        acc = tl.full([1], 1.0, dtype=tl.float32)
        for r in range(0, M):
            v = tl.load(x_ptr + r * N + col)
            acc = acc * tl.abs(v)
        tl.store(out_ptr + col, acc)
    else:
        # product over columns for each row
        pid = tl.program_id(0)
        row = pid
        acc = tl.full([1], 1.0, dtype=tl.float32)
        for c in range(0, N):
            v = tl.load(x_ptr + row * N + c)
            acc = acc * tl.abs(v)
        tl.store(out_ptr + row, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = shape

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        dim = self.shape
        if dim == 0:
            out = torch.empty((N,), dtype=x.dtype, device=x.device)
            grid = (N,)
        else:
            out = torch.empty((M,), dtype=x.dtype, device=x.device)
            grid = (M,)
        _abs_prod_kernel[grid](x, out, M, N, dim, BLOCK_M=1, BLOCK_N=1)
        return out
