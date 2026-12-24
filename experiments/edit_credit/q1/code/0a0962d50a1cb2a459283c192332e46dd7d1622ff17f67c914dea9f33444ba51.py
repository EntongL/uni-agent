import torch
import triton
import triton.language as tl


@triton.jit
def _eq_isinf_kernel(x_ptr, y_ptr, eq_out_ptr, inf_out_ptr, n_elements,
                     BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offset < n_elements

    x = tl.load(x_ptr + block_offset, mask=block_mask)
    y = tl.load(y_ptr + block_offset, mask=block_mask)

    equal = (x == y)
    # torch.isinf: NaN == NaN is False but x == +/-inf is True for inf elementwise
    # isinf matches +/-inf, excludes NaN. tl.load keeps nan distinct.
    is_inf = tl.math.isinf(x)

    tl.store(eq_out_ptr + block_offset, equal, mask=block_mask)
    tl.store(inf_out_ptr + block_offset, is_inf, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        eq_out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        inf_out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _eq_isinf_kernel[grid](x, y, eq_out, inf_out, n_elements,
                               BLOCK_SIZE=BLOCK_SIZE)
        return eq_out, inf_out
