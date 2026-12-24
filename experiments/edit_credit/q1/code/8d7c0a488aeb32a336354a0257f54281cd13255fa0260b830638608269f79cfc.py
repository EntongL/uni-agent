import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_matmul_kernel(x_ptr, other_ptr, weight_ptr, out_ptr,
                         batch_size, input_size, other_size, matmul_cols,
                         BLOCK_X: tl.constexpr,
                         BLOCK_O: tl.constexpr,
                         BLOCK_M: tl.constexpr,
                         BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    x0 = pid * BLOCK_X
    x_offs = x0 + tl.arange(0, BLOCK_X)
    x_mask = x0 + tl.arange(0, BLOCK_X) < batch_size

    x = tl.load(x_ptr + x_offs[:, None] * input_size + tl.arange(0, input_size)[None, :],
                mask=x_mask[:, None], other=0.0)

    # isin: for each x element, check membership in other
    o_offs = tl.arange(0, BLOCK_O)
    o_mask = o_offs < other_size
    other = tl.load(other_ptr + o_offs, mask=o_mask, other=0.0)
    # compare x (BLOCK_X, input_size) against other (BLOCK_O,)
    # x is float from randint, other is float
    eq = (x[:, :, None] == other[None, None, :])  # (BLOCK_X, input_size, BLOCK_O)
    mask = tl.max(tl.where(eq, 1.0, 0.0), axis=2)  # (BLOCK_X, input_size)
    mask = tl.where(x_mask[:, None], mask, 0.0)

    # matmul: mask (BLOCK_X, input_size) @ weight (input_size, matmul_cols)
    w = tl.load(weight_ptr + tl.arange(0, BLOCK_M)[:, None] * matmul_cols + tl.arange(0, BLOCK_N)[None, :],
                mask=(tl.arange(0, BLOCK_M)[:, None] < input_size) & (tl.arange(0, BLOCK_N)[None, :] < matmul_cols),
                other=0.0)
    result = tl.dot(mask, w)  # (BLOCK_X, BLOCK_N)

    out_offs = x_offs[:, None] * matmul_cols + tl.arange(0, BLOCK_N)[None, :]
    tl.store(out_ptr + out_offs, result,
             mask=x_mask[:, None] & (tl.arange(0, BLOCK_N)[None, :] < matmul_cols))


class ModelNew(nn.Module):
    def __init__(self, input_size, other_size, matmul_size):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_size))
        self.matmul_weight = nn.Parameter(torch.randn(matmul_size))
        self.input_size = input_size
        self.other_size = other_size
        self.matmul_cols = matmul_size[1]

    def forward(self, x):
        batch_size = x.shape[0]
        out = torch.empty((batch_size, self.matmul_cols), dtype=torch.float32, device=x.device)

        BLOCK_X = 32
        BLOCK_O = 32
        BLOCK_M = 32
        BLOCK_N = 64

        grid = (triton.cdiv(batch_size, BLOCK_X),)
        _isin_matmul_kernel[grid](
            x, self.other, self.matmul_weight, out,
            batch_size, self.input_size, self.other_size, self.matmul_cols,
            BLOCK_X=BLOCK_X, BLOCK_O=BLOCK_O, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
