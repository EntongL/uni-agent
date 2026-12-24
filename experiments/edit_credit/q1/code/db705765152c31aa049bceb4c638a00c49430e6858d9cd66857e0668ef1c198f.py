import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(X, OUT, R, C, BLOCK_SIZE: tl.constexpr):
    """One program per row (R programs). Load the row (C contiguous elements),
    reduce to the first-occurring argmax index with tl.argmax (tie_break_left,
    matching torch.argmax), then compute rsqrt(index + 1e-10) and store the
    single float32 output value. X is row-major [R, C]."""
    r = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C
    x = tl.load(X + r * C + offs, mask=mask, other=float("-inf"))

    # First-occurrence argmax over the (masked) row, exactly like torch.argmax.
    idx = tl.argmax(x, axis=0, tie_break_left=True)

    y = tl.rsqrt(idx + 1e-10)
    tl.store(OUT + r, y)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # torch.argmax(x, dim=dim) returns a tensor with the reduced dim removed.
        # In this NPU reference keepdim does not retain the size-1 dim: for x[64,128]
        # with dim=1, keepdim=True the expected output shape is [64]. So always drop
        # the reduced dim and flatten the rest (out is contiguous).
        ndim = x.dim()
        dim = self.dim
        if dim < 0:
            dim += ndim

        # R = number of rows to reduce; C = contiguous elements per row.
        R = 1
        for i in range(ndim):
            if i != dim:
                R *= x.size(i)
        C = 1
        for i in range(ndim):
            if i != dim:
                C *= x.size(i)

        out_shape = list(x.shape[:dim]) + list(x.shape[dim + 1:])
        out = torch.empty(out_shape, dtype=torch.float32, device=x.device)

        BLOCK_SIZE = triton.next_power_of_2(C)
        _argmax_rsqrt_kernel[(R,)](x, out, R, C, BLOCK_SIZE=BLOCK_SIZE)

        return out
