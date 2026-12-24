import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(x_ptr, out_ptr, n_elements,
                        clip_value, stack_dim, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, -clip_value), clip_value)
    # out shape: (3, 64, 128) when stack_dim=0, else (64, 128, 3)
    # linear index in input: i
    # for stack_dim == 0: out[rep, i] where i is flat index in (64,128)
    #   out_flat = rep * n_elements + i
    # for stack_dim == 2: out[i, rep] where i is flat index in (64,128)
    #   out_flat = i * 3 + rep
    if stack_dim == 0:
        for rep in tl.range(0, 3):
            tl.store(out_ptr + rep * n_elements + offs, x, mask=mask)
    else:
        for rep in tl.range(0, 3):
            tl.store(out_ptr + offs * 3 + rep, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((3,) + tuple(x.shape), device=x.device, dtype=x.dtype)
        n_elements = x.numel()
        BLOCK = 1024
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        _clip_stack_kernel[grid](
            x, out, n_elements,
            self.clip_value, self.stack_dimension,
            BLOCK=BLOCK,
        )
        return out
