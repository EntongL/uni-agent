import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(x_ptr, values_ptr, out_ptr,
                          x_len, v_len, y_len,
                          BLOCK_X: tl.constexpr, BLOCK_V: tl.constexpr):
    pid_j = tl.program_id(0)
    pid_i = tl.program_id(1)

    # values mask
    v_off = tl.arange(0, BLOCK_V)
    v_mask = v_off < v_len
    vals = tl.load(values_ptr + v_off, mask=v_mask, other=0)

    # x[j]
    xv = tl.load(x_ptr + pid_j)

    # membership: is xv equal to any of values?
    match = tl.sum(tl.where(vals == xv, 1, 0), axis=0)
    res = match > 0

    tl.store(out_ptr + pid_i * x_len + pid_j, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        x_len = x.shape[0]
        y_len = y.shape[0]
        v_len = values.shape[0]
        out = torch.empty((y_len, x_len), dtype=torch.bool, device=x.device)

        BLOCK_X = triton.next_power_of_2(max(x_len, 1))
        BLOCK_V = triton.next_power_of_2(max(v_len, 1))

        grid = (x_len, y_len)
        _meshgrid_isin_kernel[grid](x, values, out, x_len, v_len, y_len,
                                    BLOCK_X=BLOCK_X, BLOCK_V=BLOCK_V)
        return out
