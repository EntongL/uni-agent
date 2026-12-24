import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(x_ptr, y_ptr, values_ptr, out_ptr,
                           x_len, y_len, values_len,
                           BLOCK_Y: tl.constexpr, BLOCK_V: tl.constexpr):
    # grid over x indices; each program handles one x row (all y)
    x_idx = tl.program_id(0)
    if x_idx >= x_len:
        return
    x_val = tl.load(x_ptr + x_idx)
    # load values block
    v_offsets = tl.arange(0, BLOCK_V)
    v_mask = v_offsets < values_len
    vals = tl.load(values_ptr + v_offsets, mask=v_mask, other=0)
    x_in = (x_val == vals)  # [BLOCK_V]
    x_match = tl.max(tl.where(x_in, 1, 0), axis=0)  # scalar 0/1
    # write row across y
    y_offsets = tl.arange(0, BLOCK_Y)
    y_mask = y_offsets < y_len
    tl.store(out_ptr + x_idx * y_len + y_offsets,
             tl.where(y_mask, x_match, 0), mask=y_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        x_len = x.shape[0]
        y_len = y.shape[0]
        values_len = values.shape[0]
        out = torch.empty((x_len, y_len), dtype=torch.bool, device=x.device)
        BLOCK_Y = triton.next_power_of_2(y_len)
        BLOCK_V = triton.next_power_of_2(values_len)
        _meshgrid_isin_kernel[(x_len,)](
            x, y, values, out, x_len, y_len, values_len,
            BLOCK_Y=BLOCK_Y, BLOCK_V=BLOCK_V,
        )
        return out
