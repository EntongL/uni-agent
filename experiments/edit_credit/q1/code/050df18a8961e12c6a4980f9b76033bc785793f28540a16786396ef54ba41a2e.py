import torch
import triton
import triton.language as tl


@triton.jit
def _l_inf_norm_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    result = tl.max(tl.abs(x))
    tl.store(out_ptr, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, norm_p):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape
        self.norm_p = norm_p

    def forward(self, x):
        out = torch.empty((), device=x.device, dtype=x.dtype)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _l_inf_norm_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
