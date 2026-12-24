import torch
import triton
import triton.language as tl


@triton.jit
def _softplus_hardswish_kernel(
    x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # softplus: log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x))
    # hardswish: x * relu6(x + 3) / 6
    out = sp * tl.minimum(tl.maximum(sp + 3.0, 0.0), 6.0) / 6.0
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, n_layer):
        super().__init__()
        self.n_layer = n_layer

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (triton.cdiv(n, 256),)
        _softplus_hardswish_kernel[grid](x, out, n, BLOCK_SIZE=256)
        return out
