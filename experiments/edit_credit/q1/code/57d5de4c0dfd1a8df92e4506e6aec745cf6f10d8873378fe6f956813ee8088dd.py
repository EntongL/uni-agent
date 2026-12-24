import torch
import triton
import triton.language as tl


@triton.jit
def diag_extract_kernel(x_ptr, out_ptr, row_stride, col_stride, n):
    # Each program extracts one diagonal element of the squeezed square matrix.
    # Leading size-1 dims always index 0, so their stride contribution is 0.
    idx = tl.program_id(0)
    val = tl.load(x_ptr + idx * row_stride + idx * col_stride)
    tl.store(out_ptr + idx, val)


class ModelNew(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        nonzero = [d for d in shape if d != 1]
        n = nonzero[-1]  # square matrix size after squeeze
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        row_stride = x.stride(-2)
        col_stride = x.stride(-1)
        diag_extract_kernel[(n,)](x, out, row_stride, col_stride, n)
        return out
