import torch
import triton
import triton.language as tl


@triton.jit
def _div_isnan_kernel(x_ptr, out_ptr, dv_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    dv = tl.load(dv_ptr)
    q = x / dv
    result = q != q
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, div_value):
        super().__init__()
        self.div_value = torch.as_tensor(div_value, dtype=torch.float32)

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        dv = self.div_value.to(device=x.device, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK = 256
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        _div_isnan_kernel[grid](x, out, dv, n_elements, BLOCK=BLOCK)
        return out
