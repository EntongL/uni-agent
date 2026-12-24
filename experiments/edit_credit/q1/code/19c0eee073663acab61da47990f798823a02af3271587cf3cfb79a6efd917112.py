import torch
import triton
import triton.language as tl


@triton.jit
def _div_isnan_kernel(x_ptr, dv_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    dv = tl.load(dv_ptr)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    q = x / dv
    res = (q != q)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, div_value):
        super().__init__()
        self.div_value = div_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        dv = torch.tensor(float(self.div_value), device=x.device, dtype=x.dtype)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _div_isnan_kernel[grid](x, dv, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
