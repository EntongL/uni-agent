import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(x_ptr, out_ptr, clip_value,
                        M, N, stack_dim,
                        BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    if stack_dim == 0:
        # output shape (3, M, N); x shape (M, N)
        rows_per = M
        total = 3 * M
        row = pid
        if row >= total:
            return
        src_row = row % M
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        vals = tl.load(x_ptr + src_row * N + offs, mask=mask, other=0.0)
        vals = tl.minimum(tl.maximum(vals, -clip_value), clip_value)
        tl.store(out_ptr + row * N + offs, vals, mask=mask)
    else:
        # stack_dim == 1: output shape (M, 3, N); x shape (M, N)
        row = pid
        if row >= M:
            return
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        vals = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
        vals = tl.minimum(tl.maximum(vals, -clip_value), clip_value)
        for k in tl.range(0, 3):
            tl.store(out_ptr + row * 3 * N + k * N + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, 3, N), dtype=x.dtype, device=x.device) \
            if self.stack_dimension == 1 else \
            torch.empty((3, M, N), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(N)
        if self.stack_dimension == 0:
            grid = (3 * M,)
        else:
            grid = (M,)
        _clip_stack_kernel[grid](
            x, out, self.clip_value, M, N, self.stack_dimension,
            BLOCK=BLOCK,
        )
        return out
