import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(x_ptr, out_ptr, M, N, clip_value, stack_dim, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if row >= M:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, -clip_value), clip_value)
    if stack_dim == 0:
        # out shape (3, M, N): out[s, row, col]
        for s in tl.static_range(3):
            tl.store(out_ptr + (s * M + row) * N + cols, x, mask=mask)
    else:
        # stack_dim == 1: out shape (M, 3, N): out[row, s, col]
        for s in tl.static_range(3):
            tl.store(out_ptr + (row * 3 + s) * N + cols, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        if self.stack_dimension == 0:
            out = torch.empty((3, M, N), dtype=x.dtype, device=x.device)
        else:
            out = torch.empty((M, 3, N), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(N)
        _clip_stack_kernel[(M,)](
            x, out, M, N, self.clip_value, self.stack_dimension,
            BLOCK=BLOCK,
        )
        return out
