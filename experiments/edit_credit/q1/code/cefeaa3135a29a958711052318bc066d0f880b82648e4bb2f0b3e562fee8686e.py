import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(
    x_ptr, values_ptr, out_ptr,
    x_len, y_len, values_len,
    BLOCK: tl.constexpr,
):
    # out[i, j] = (x[i] in values), shape (x_len, y_len)
    # Load x values and compute which are in values
    x_idx = tl.arange(0, BLOCK)
    x_mask = x_idx < x_len
    x_vals = tl.load(x_ptr + x_idx, mask=x_mask, other=0)

    # For each x_val, check membership in values
    in_values = tl.zeros((BLOCK,), dtype=tl.int1)
    for v in range(0, values_len):
        v_val = tl.load(values_ptr + v)
        in_values = in_values | (x_vals == v_val)

    # Write output: out[i, j] = in_values[i] for all j
    for j in range(0, y_len):
        col = tl.arange(0, BLOCK)
        col_mask = col < y_len
        mask = x_mask[:, None] & col_mask[None, :]
        # in_values is (BLOCK,), broadcast to (BLOCK, BLOCK)
        result = in_values[:, None].to(tl.int32)
        result = result * tl.ones((BLOCK, BLOCK), dtype=tl.int32)
        tl.store(
            out_ptr + x_idx[:, None] * y_len + col[None, :],
            result.to(out_ptr.dtype.element_ty),
            mask=mask,
        )


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        x_len = x.shape[0]
        y_len = y.shape[0]
        values_len = values.shape[0]
        out = torch.zeros((x_len, y_len), dtype=torch.bool, device=x.device)
        _meshgrid_isin_kernel[(1, 1)](x, values, out, x_len, y_len, values_len, BLOCK=8)
        return out
