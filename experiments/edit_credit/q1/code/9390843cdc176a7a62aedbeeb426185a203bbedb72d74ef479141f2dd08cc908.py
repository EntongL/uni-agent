import torch
import triton
import triton.language as tl


@triton.jit
def _eq_isinf_kernel(x_ptr, y_ptr, eq_ptr, inf_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    eq = x == y
    is_inf = tl.abs(x) == float("inf")
    tl.store(eq_ptr + offs, eq, mask=mask)
    tl.store(inf_ptr + offs, is_inf, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        y_flat = y.reshape(-1)
        n = x_flat.numel()
        eq = torch.empty_like(x_flat, dtype=torch.bool)
        inf = torch.empty_like(x_flat, dtype=torch.bool)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _eq_isinf_kernel[grid](x_flat, y_flat, eq, inf, n, BLOCK_SIZE=BLOCK_SIZE)
        return eq.reshape(orig_shape), inf.reshape(orig_shape)
