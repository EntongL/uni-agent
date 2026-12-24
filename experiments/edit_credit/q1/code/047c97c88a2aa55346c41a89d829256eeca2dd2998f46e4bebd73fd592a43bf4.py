import torch
import triton
import triton.language as tl


@triton.jit
def _eq_isinf_kernel(X, Y, EqOut, InfOut, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    x = tl.load(X + block_off, mask=block_mask)
    y = tl.load(Y + block_off, mask=block_mask)
    eq = (x == y)
    xi_finite_cast = x.to(tl.float32)
    inf_mask = (xi_finite_cast == float("inf")) | (xi_finite_cast == float("-inf"))
    tl.store(EqOut + block_off, eq, mask=block_mask)
    tl.store(InfOut + block_off, inf_mask, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        n_elements = x.numel()
        eq_out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        inf_out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        BLOCK_SIZE = 16
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _eq_isinf_kernel[grid](x, y, eq_out, inf_out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return eq_out, inf_out
