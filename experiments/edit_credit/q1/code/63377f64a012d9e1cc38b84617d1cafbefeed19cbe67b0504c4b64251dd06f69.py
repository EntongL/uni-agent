import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(x_ptr, out_ptr, n_elements, dim0, dim1,
                       clip_value, stack_dim, BLOCK: tl.constexpr):
    total = tl.num_programs(0)
    prog = tl.program_id(0)
    for i in range(prog, n_elements, total):
        idx = i
        # compute row/col in input (dim0 x dim1)
        row = idx // dim1
        col = idx % dim1
        val = tl.load(x_ptr + idx)
        val = tl.minimum(tl.maximum(val, -clip_value), clip_value)
        if stack_dim == 0:
            # output shape (3, dim0, dim1)
            # stack copies along dim 0
            for s in tl.static_range(3):
                oidx = (s * dim0 + row) * dim1 + col
                tl.store(out_ptr + oidx, val)
        elif stack_dim == 1:
            # output shape (dim0, 3, dim1)
            for s in tl.static_range(3):
                oidx = (row * 3 + s) * dim1 + col
                tl.store(out_ptr + oidx, val)
        else:
            # output shape (dim0, dim1, 3)
            for s in tl.static_range(3):
                oidx = (row * dim1 + col) * 3 + s
                tl.store(out_ptr + oidx, val)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        if self.stack_dimension == 0:
            out_shape = [3] + shape
        elif self.stack_dimension == 1:
            out_shape = shape[:1] + [3] + shape[1:]
        else:
            out_shape = shape + [3]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        n_elements = x.numel()
        dim0 = shape[0]
        dim1 = shape[1] if len(shape) > 1 else 1
        grid = (1,)
        _clip_stack_kernel[grid](
            x, out, n_elements, dim0, dim1,
            self.clip_value, self.stack_dimension,
            BLOCK=128,
        )
        return out
