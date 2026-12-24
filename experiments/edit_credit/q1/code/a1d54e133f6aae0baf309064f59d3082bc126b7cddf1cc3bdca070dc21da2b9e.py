import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_matmul_kernel(x_ptr, other_ptr, w_ptr, out_ptr,
                         input_size, other_size, out_size,
                         BLOCK_X: tl.constexpr, BLOCK_O: tl.constexpr,
                         BLOCK_W: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)

    # load x row
    x_off = row * input_size + tl.arange(0, BLOCK_X)
    x_mask = tl.arange(0, BLOCK_X) < input_size
    x = tl.load(x_ptr + x_off, mask=x_mask, other=0.0)

    # isin: check membership in other
    o_off = tl.arange(0, BLOCK_O)
    o_mask = o_off < other_size
    other = tl.load(other_ptr + o_off, mask=o_mask, other=0.0)
    # x shape [BLOCK_X], other shape [BLOCK_O] -> compare all pairs
    match = (x[:, None] == other[None, :])  # [BLOCK_X, BLOCK_O]
    isin = tl.max(match.to(tl.float32), axis=1)  # [BLOCK_X]

    # matmul with w: out[row, col_block] = sum_j isin[row, j] * w[j, col]
    w_off = tl.arange(0, BLOCK_W)
    w_mask = w_off < out_size
    w = tl.load(w_ptr + w_off[:, None] * out_size + (col * BLOCK_W + tl.arange(0, BLOCK_W)[None, :]),
                mask=w_mask[:, None] & (col * BLOCK_W + tl.arange(0, BLOCK_W)[None, :] < out_size),
                other=0.0)
    # w is [BLOCK_W, BLOCK_W] where rows are input features, cols are output cols
    # out = isin [BLOCK_X] @ w [BLOCK_X, BLOCK_W_out]
    result = tl.sum(isin[:, None] * w, axis=0)
    out_off = col * BLOCK_W + tl.arange(0, BLOCK_W)
    tl.store(out_ptr + row * out_size + out_off, result,
             mask=out_off < out_size)


class ModelNew(nn.Module):
    def __init__(self, input_size, other_size, matmul_size):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_size))
        self.matmul_weight = nn.Parameter(torch.randn(matmul_size))
        self._input_size = input_size
        self._other_size = other_size if isinstance(other_size, int) else other_size[0]
        self._out_size = matmul_size if isinstance(matmul_size, int) else matmul_size[-1]

    def forward(self, x):
        out = torch.empty((x.shape[0], self._out_size), dtype=torch.float32, device=x.device)
        grid = (x.shape[0], (self._out_size + 31) // 32)
        _isin_matmul_kernel[grid](
            x, self.other, self.matmul_weight, out,
            self._input_size, self._other_size, self._out_size,
            BLOCK_X=32, BLOCK_O=32, BLOCK_W=32,
        )
        return out
