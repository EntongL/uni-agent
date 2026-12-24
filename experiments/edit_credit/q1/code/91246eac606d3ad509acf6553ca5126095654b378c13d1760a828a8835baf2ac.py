import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_masked_select_kernel(x_ptr, mask_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0)
    m = tl.load(mask_ptr + offs, mask=mask, other=0)
    result = tl.exp(x) - 1
    sel = (m > 0) & mask
    idx = tl.cumsum(sel.to(result.dtype), 0) - 1
    tl.store(out_ptr + idx, result, mask=sel)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mask_value):
        super().__init__()
        self.dummy_param = torch.nn.Parameter(torch.zeros(input_size))
        self.mask_value = mask_value

    def forward(self, x):
        n = x.numel()
        mask = (self.dummy_param > 0).to(x.dtype)
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        BLOCK = max(16, triton.next_power_of_2(n))
        _expm1_masked_select_kernel[(1,)](x, mask, out, n, BLOCK=BLOCK)
        k = int(mask.sum().item())
        return out[:k]
