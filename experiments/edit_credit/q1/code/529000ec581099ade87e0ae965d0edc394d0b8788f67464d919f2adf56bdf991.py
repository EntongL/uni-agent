import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_maximum_kernel(x_ptr, out_ptr, n_elements, min_val, max_val, max_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, min_val), max_val)
    x = tl.maximum(x, max_value)
    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, min_val, max_val, max_value):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.min_val = min_val
        self.max_val = max_val
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _clamp_maximum_kernel[grid](
            x, out, n_elements, self.min_val, self.max_val, self.max_value,
            BLOCK=BLOCK,
        )
        return out
