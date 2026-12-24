import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(
    x_ptr, values_ptr, out_ptr,
    NUM_X: tl.constexpr, NUM_VALUES: tl.constexpr, NUM_Y,
):
    # Each program handles one row of the output
    row = tl.program_id(0)
    if row < NUM_Y:
        # Load x values
        x_offsets = tl.arange(0, NUM_X)
        x_vals = tl.load(x_ptr + x_offsets)
        # For each x_val, check if it's in values
        result = tl.zeros([NUM_X], dtype=tl.int8)
        for v in range(NUM_VALUES):
            v_val = tl.load(values_ptr + v)
            result += (x_vals == v_val).to(tl.int8)
        # Store: 1 if in values, 0 otherwise
        tl.store(out_ptr + row * NUM_X + x_offsets, result)


class ModelNew(torch.nn.Module):
    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        num_x = x.shape[0]
        num_y = y.shape[0]
        num_values = values.shape[0]
        out = torch.empty((num_y, num_x), dtype=torch.int8, device=x.device)
        _meshgrid_isin_kernel[(num_y,)](x, values, out, NUM_X=num_x, NUM_VALUES=num_values, NUM_Y=num_y)
        return out > 0
