import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_logical_and_kernel(x_ptr, elements_ptr, out_ptr, x_numel, elements_numel):
    pid = tl.program_id(0)
    tile_size = 128
    x_offset = pid * tile_size + tl.arange(0, tile_size)
    x_mask = x_offset < x_numel
    x_vals = tl.load(x_ptr + x_offset, mask=x_mask, other=0.0)

    # Load all elements (64 elements, use 128 slot with mask)
    elem_offset = tl.arange(0, 128)
    elem_mask = elem_offset < elements_numel
    elem_vals = tl.load(elements_ptr + elem_offset, mask=elem_mask, other=0.0)

    # isin: for each x_val, check if it equals any element
    # Use max reduction instead of tl.any
    # Compare: x_vals[:, None] == elem_vals[None, :] gives (128, 128) bool
    # Sum along axis 1, then check > 0
    match = (x_vals[:, None] == elem_vals[None, :]).to(tl.int32)
    isin_result = tl.max(match, axis=1) > 0

    # logical_and(x == 1, mask)
    result = (x_vals == 1) & isin_result

    tl.store(out_ptr + x_offset, result, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        x_numel = x.numel()
        elements_numel = self.elements.numel()
        grid_size = (x_numel + 127) // 128
        _isin_logical_and_kernel[(grid_size,)](
            x, self.elements, out, x_numel, elements_numel
        )
        return out
