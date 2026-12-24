import torch
import triton
import triton.language as tl


@triton.jit
def _div_isnan_kernel(x_ptr, out_ptr, div_value):
    idx = tl.program_id(0)
    val = tl.load(x_ptr + idx)
    result = val / div_value
    is_nan = (result != result)
    tl.store(out_ptr + idx, is_nan.to(out_ptr.dtype.element_type))


class ModelNew(torch.nn.Module):
    def __init__(self, div_value):
        super().__init__()
        self.div_value = div_value

    def forward(self, x):
        x_flat = x.flatten()
        n = x_flat.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        grid = (n,)
        _div_isnan_kernel[grid](x_flat, out.flatten(), self.div_value)
        return out
