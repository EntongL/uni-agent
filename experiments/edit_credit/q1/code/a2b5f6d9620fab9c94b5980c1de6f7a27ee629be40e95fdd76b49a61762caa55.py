import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(
    x_ptr, y_ptr, values_ptr, out_ptr,
    num_x: tl.constexpr, num_y: tl.constexpr, num_values: tl.constexpr,
):
    # Each program handles one row of the output (one element of y)
    row = tl.program_id(0)
    # Load x values
    x_offsets = tl.arange(0, num_x)
    x_vals = tl.load(x_ptr + x_offsets)
    # Load values
    val_offsets = tl.arange(0, num_values)
    val_vals = tl.load(values_ptr + val_offsets)
    # For each x_val, check if it's in values
    # isin: x_val is in values if any(x_val == val_vals)
    # Compute: for each x position, check against all values
    result = tl.zeros([num_x], dtype=tl.int1)
    for v in range(num_values):
        v_val = tl.load(values_ptr + v)
        result |= (x_vals == v_val)
    # Store result
    tl.store(out_ptr + row * num_x + x_offsets, result.to(out_ptr.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        num_x = x.shape[0]
        num_y = y.shape[0]
        num_values = values.shape[0]
        out = torch.empty((num_y, num_x), dtype=torch.bool, device=x.device)
        _meshgrid_isin_kernel[(num_y,)](x, y, values, out, num_x, num_y, num_values)
        return out
