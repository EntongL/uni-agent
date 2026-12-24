import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(x_ptr, values_ptr, out_ptr,
                          y_len, v_len,
                          BLOCK_V: tl.constexpr):
    pid_i = tl.program_id(0)  # row, indexes x
    pid_j = tl.program_id(1)  # col

    # values mask
    v_off = tl.arange(0, BLOCK_V)
    v_mask = v_off < v_len
    vals = tl.load(values_ptr + v_off, mask=v_mask, other=0)

    # grid_x[i, j] == x[i]
    xv = tl.load(x_ptr + pid_i)

    # membership: is xv equal to any of values?
    match = tl.sum(tl.where(v_mask & (vals == xv), 1, 0), axis=0)
    res = match > 0

    tl.store(out_ptr + pid_i * y_len + pid_j, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        x_len = x.shape[0]
        y_len = y.shape[0]
        v_len = values.shape[0]
        # torch.meshgrid(x, y)[0] has shape (len(x), len(y)); grid_x[i, j] = x[i]
        out = torch.empty((x_len, y_len), dtype=torch.bool, device=x.device)

        BLOCK_V = 1 if v_len <= 1 else triton.next_power_of_2(v_len)

        grid = (x_len, y_len)
        _meshgrid_isin_kernel[grid](x, values, out, y_len, v_len,
                                    BLOCK_V=BLOCK_V)
        return out
