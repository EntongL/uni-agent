import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_matmul_kernel(x_ptr, other_ptr, weight_ptr, out_ptr,
                         batch_size, input_size, other_size, matmul_cols,
                         BLOCK_X: tl.constexpr,
                         BLOCK_O: tl.constexpr,
                         BLOCK_I: tl.constexpr,
                         BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    x0 = pid * BLOCK_X
    x_offs = x0 + tl.arange(0, BLOCK_X)
    x_mask = x0 + tl.arange(0, BLOCK_X) < batch_size

    i_offs = tl.arange(0, BLOCK_I)
    i_mask = i_offs < input_size
    x = tl.load(x_ptr + x_offs[:, None] * input_size + i_offs[None, :],
                mask=x_mask[:, None] & i_mask[None, :], other=0.0)

    # isin: for each x element, check membership in other
    o_offs = tl.arange(0, BLOCK_O)
    o_mask = o_offs < other_size
    other = tl.load(other_ptr + o_offs, mask=o_mask, other=0.0)
    eq = (x[:, :, None] == other[None, None, :])  # (BLOCK_X, BLOCK_I, BLOCK_O)
    mask = tl.max(tl.where(eq, 1.0, 0.0), axis=2)  # (BLOCK_X, BLOCK_I)
    mask = tl.where(x_mask[:, None] & i_mask[None, :], mask, 0.0)

    # matmul: mask (BLOCK_X, BLOCK_I) @ weight (BLOCK_I, BLOCK_N)
    n_offs = tl.arange(0, BLOCK_N)
    w = tl.load(weight_ptr + i_offs[:, None] * matmul_cols + n_offs[None, :],
                mask=i_mask[:, None] & (n_offs[None, :] < matmul_cols),
                other=0.0)
    result = tl.dot(mask, w)  # (BLOCK_X, BLOCK_N)

    out_offs = x_offs[:, None] * matmul_cols + n_offs[None, :]
    tl.store(out_ptr + out_offs, result,
             mask=x_mask[:, None] & (n_offs[None, :] < matmul_cols))


class ModelNew(nn.Module):
    def __init__(self, input_size, other_size, matmul_size):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_size))
        self.matmul_weight = nn.Parameter(torch.randn(matmul_size))
        self.input_size = input_size
        self.other_size = other_size[0] if isinstance(other_size, (tuple, list)) else other_size
        self.matmul_cols = matmul_size[1]

    def forward(self, x):
        batch_size = x.shape[0]
        out = torch.empty((batch_size, self.matmul_cols), dtype=torch.float32, device=x.device)

        BLOCK_X = 32
        BLOCK_O = 32
        BLOCK_I = 32
        BLOCK_N = 64

        grid = (triton.cdiv(batch_size, BLOCK_X),)
        _isin_matmul_kernel[grid](
            x, self.other, self.matmul_weight, out,
            batch_size, self.input_size, self.other_size, self.matmul_cols,
            BLOCK_X=BLOCK_X, BLOCK_O=BLOCK_O, BLOCK_I=BLOCK_I, BLOCK_N=BLOCK_N,
        )
        return out
