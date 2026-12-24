import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    ptr = X + row * N
    best_val = -float('inf')
    best_idx = 0
    for i in range(0, N, BLOCK_SIZE):
        cols = i + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        vals = tl.load(ptr + cols, mask=mask, other=-float('inf'))
        row_max = tl.max(vals)
        if row_max > best_val:
            best_val = row_max
            best_idx = tl.argmax(vals, 0) + i
    result = tl.rsqrt(best_idx.to(tl.float32) + 1e-10)
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        rows = x_shape[0]
        cols = x_shape[1]
        out_shape = (rows, 1) if self.keepdim else (rows,)

        out = torch.empty(out_shape, dtype=torch.float32, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(cols)
        grid = (rows,)
        _argmax_rsqrt_kernel[grid](x, out, cols, BLOCK_SIZE=BLOCK_SIZE, num_warps=4)
        return out
