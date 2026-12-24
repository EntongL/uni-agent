import torch
import triton
import triton.language as tl


@triton.jit
def meshgrid_isin_kernel(X, Y, Values, Out, x_len: tl.constexpr, y_len: tl.constexpr, v_len: tl.constexpr):
    """For each (i, j) in grid, check if x[i] is in values."""
    for i in range(x_len):
        x_val = tl.load(X + i)
        # check if x_val is in values
        found = tl.zeros((), dtype=tl.int1)
        for k in range(v_len):
            v_val = tl.load(Values + k)
            found = found | (x_val == v_val)
        for j in range(y_len):
            tl.store(Out + i * y_len + j, found)


class ModelNew(torch.nn.Module):
    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        x_len = x.shape[0]
        y_len = y.shape[0]
        v_len = values.shape[0]
        out = torch.empty((x_len, y_len), dtype=torch.bool, device=x.device)
        meshgrid_isin_kernel[(1,)](x, y, values, out, x_len, y_len, v_len)
        return out
