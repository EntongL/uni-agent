import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_matmul_kernel(
    x_ptr, other_ptr, weight_ptr, out_ptr,
    x_rows, x_cols, other_n, weight_cols,
    BLOCK_X: tl.constexpr, BLOCK_OTHER: tl.constexpr, BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= x_rows:
        return
    # load x row
    x_off = row * x_cols + tl.arange(0, BLOCK_X)
    x_mask = tl.arange(0, BLOCK_X) < x_cols
    x = tl.load(x_ptr + x_off, mask=x_mask, other=0.0)
    # isin: for each x element, check membership in other
    mask_off = tl.arange(0, BLOCK_OTHER)
    o_mask = mask_off < other_n
    other = tl.load(other_ptr + mask_off, mask=o_mask, other=0.0)
    # broadcast compare: x[BLOCK_X, 1] == other[1, BLOCK_OTHER]
    match = (x[:, None] == other[None, :]).to(tl.float32)
    isin = tl.max(match, axis=1).to(tl.float32)
    # matmul: isin[1, BLOCK_X] @ weight[BLOCK_X, BLOCK_W]
    w_off = tl.arange(0, BLOCK_W)
    w_mask = w_off < weight_cols
    w = tl.load(weight_ptr + tl.arange(0, BLOCK_X)[:, None] * weight_cols + w_off[None, :],
                mask=(tl.arange(0, BLOCK_X)[:, None] < x_cols) & w_mask[None, :], other=0.0)
    result = tl.sum(isin[:, None] * w, axis=0)
    tl.store(out_ptr + row * weight_cols + w_off, result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, other_size, matmul_size):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_size))
        self.matmul_weight = nn.Parameter(torch.randn(matmul_size))
        self._input_size = input_size
        self._other_size = other_size if isinstance(other_size, int) else other_size[0]
        self._weight_cols = matmul_size[1]

    def forward(self, x):
        out = torch.empty((x.shape[0], self._weight_cols), dtype=torch.float32, device=x.device)
        BLOCK_X = triton.next_power_of_2(self._input_size)
        BLOCK_OTHER = triton.next_power_of_2(self._other_size)
        BLOCK_W = triton.next_power_of_2(self._weight_cols)
        grid = (x.shape[0],)
        _isin_matmul_kernel[grid](
            x, self.other, self.matmul_weight, out,
            x.shape[0], self._input_size, self._other_size, self._weight_cols,
            BLOCK_X=BLOCK_X, BLOCK_OTHER=BLOCK_OTHER, BLOCK_W=BLOCK_W,
        )
        return out
