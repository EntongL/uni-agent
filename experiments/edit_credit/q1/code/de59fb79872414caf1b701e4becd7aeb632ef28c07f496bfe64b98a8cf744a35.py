import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(x_ptr, out_ptr, n_elements,
                        clip_value, stack_dim,
                        dim0, dim1, dim2,
                        BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    val = tl.minimum(tl.maximum(val, -clip_value), clip_value)
    if stack_dim == 0:
        o0 = offs
        o1 = dim0 + offs
        o2 = 2 * dim0 + offs
    elif stack_dim == 1:
        o0 = offs
        o1 = dim1 + offs
        o2 = 2 * dim1 + offs
    else:
        o0 = offs
        o1 = dim2 + offs
        o2 = 2 * dim2 + offs
    tl.store(out_ptr + o0, val, mask=mask)
    tl.store(out_ptr + o1, val, mask=mask)
    tl.store(out_ptr + o2, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        out_shape = list(shape)
        out_shape.insert(self.stack_dimension, 3)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        n_elements = x.numel()
        BLOCK = 1024
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        _clip_stack_kernel[grid](
            x, out, n_elements,
            self.clip_value, self.stack_dimension,
            out_shape[0], out_shape[1], out_shape[2],
            BLOCK=BLOCK,
        )
        return out
