import torch
import triton
import triton.language as tl


@triton.jit
def _maximum_isinf_kernel(x_ptr, init_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    init = tl.load(init_ptr)
    result = tl.maximum(x, init)
    inf = tl.full([1], float('inf'), dtype=tl.float32)
    is_inf = (result == inf) | (result == -inf)
    tl.store(out_ptr + offs, is_inf, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, initial_tensor):
        super().__init__()
        self.initial_tensor = torch.nn.Parameter(initial_tensor)

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _maximum_isinf_kernel[grid](x, self.initial_tensor, out, n_elements, BLOCK=BLOCK)
        return out
