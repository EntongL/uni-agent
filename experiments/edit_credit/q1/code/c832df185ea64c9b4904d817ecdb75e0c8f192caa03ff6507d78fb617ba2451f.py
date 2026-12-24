import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_logical_and_kernel(
    x_ptr, elements_ptr, out_ptr,
    x_numel, elements_numel,
    BLOCK_SIZE: tl.constexpr,
    ELEM_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    x_offsets = block_start + tl.arange(0, BLOCK_SIZE)
    x_mask = x_offsets < x_numel

    x_vals = tl.load(x_ptr + x_offsets, mask=x_mask, other=0.0)

    # Load elements vector
    e_offsets = tl.arange(0, ELEM_BLOCK)
    e_mask = e_offsets < elements_numel
    e_vals = tl.load(elements_ptr + e_offsets, mask=e_mask, other=float('inf'))

    # Broadcast compare: [BLOCK_SIZE, ELEM_BLOCK]
    eq = (x_vals[:, None] == e_vals[None, :])
    # Mask out padding elements
    eq = eq & e_mask[None, :]
    # Reduce: any match along elements axis
    isin = tl.max(eq.to(tl.int32), axis=1).to(tl.int1)

    # x == 1 check
    x_eq_1 = (x_vals == 1.0)

    result = x_eq_1 & isin

    tl.store(out_ptr + x_offsets, result, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        x_numel = x.numel()
        elements_numel = self.elements.numel()

        ELEM_BLOCK = triton.next_power_of_2(elements_numel)
        BLOCK_SIZE = 256

        grid = (triton.cdiv(x_numel, BLOCK_SIZE),)
        _isin_logical_and_kernel[grid](
            x, self.elements, out,
            x_numel, elements_numel,
            BLOCK_SIZE=BLOCK_SIZE,
            ELEM_BLOCK=ELEM_BLOCK,
        )
        return out
