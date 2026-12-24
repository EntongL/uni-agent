import torch
import triton
import triton.language as tl


@triton.jit
def _div_isnan_kernel(x_ptr, out_ptr, dv_ptr):
    idx = tl.program_id(0)
    dv = tl.load(dv_ptr)
    val = tl.load(x_ptr + idx)
    result = val / dv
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
        dv_tensor = torch.tensor([self.div_value], device=x.device, dtype=x.dtype)
        grid = (n,)
        _div_isnan_kernel[grid](x_flat, out.flatten(), dv_tensor)
        return out
