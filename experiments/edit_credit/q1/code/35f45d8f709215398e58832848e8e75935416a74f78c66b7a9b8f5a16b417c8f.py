import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_scale_kernel(x_ptr, scale_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.load(scale_ptr + (offs % tl.num_programs(0) * 0 + offs), mask=mask)
    # scale has shape (1, input_size); broadcast along batch. offs is flat over
    # (batch, input_size); the scale index is offs % input_size.
    out = tl.sqrt(x) * s
    tl.store(out_ptr + offs, out, mask=mask)


@triton.jit
def _sqrt_scale_kernel2(x_ptr, scale_ptr, out_ptr, input_size, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.load(scale_ptr + (offs % input_size), mask=mask)
    out = tl.sqrt(x) * s
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, param_dict):
        super().__init__()
        self.params = nn.ParameterDict(param_dict)

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        input_size = self.params["scale"].shape[-1]
        BLOCK = 1024
        grid = (256,)
        _sqrt_scale_kernel2[grid](
            x, self.params["scale"], out, input_size, n_elements, BLOCK=BLOCK,
        )
        return out
