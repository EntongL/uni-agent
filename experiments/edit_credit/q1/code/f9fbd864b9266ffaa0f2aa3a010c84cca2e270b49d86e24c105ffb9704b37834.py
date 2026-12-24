import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_matmul_kernel(
    x_ptr, other_ptr, weight_ptr, out_ptr,
    batch_size, input_size, other_size, matmul_out,
    BLOCK_X: tl.constexpr,
    BLOCK_O: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    rows_per_block = batch_size // BLOCK_X
    row0 = (pid // matmul_out) * BLOCK_X
    col0 = (pid % matmul_out) * BLOCK_W

    # load x tile: [BLOCK_X, input_size]
    x_off = row0 + tl.arange(0, BLOCK_X)
    x_cols = tl.arange(0, input_size)
    x = tl.load(x_ptr + x_off[:, None] * input_size + x_cols[None, :])

    # isin: for each element check if in other
    other_cols = tl.arange(0, BLOCK_O)
    other = tl.load(other_ptr + other_cols)
    # x shape [BLOCK_X, input_size], other [BLOCK_O]
    # result: [BLOCK_X, input_size] bool -> float
    isin = (x[:, :, None] == other[None, None, :]).any(axis=2).to(tl.float32)

    # matmul: isin [BLOCK_X, input_size] @ weight [input_size, BLOCK_W]
    w_cols = col0 + tl.arange(0, BLOCK_W)
    w = tl.load(weight_ptr + tl.arange(0, input_size)[:, None] * matmul_out + w_cols[None, :])
    result = tl.dot(isin, w)

    out_off = x_off[:, None] * matmul_out + w_cols[None, :]
    tl.store(out_ptr + out_off, result)


class ModelNew(nn.Module):
    def __init__(self, input_size, other_size, matmul_size):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_size))
        self.matmul_weight = nn.Parameter(torch.randn(matmul_size))
        self.input_size = input_size
        self.other_size = other_size
        self.matmul_size = matmul_size

    def forward(self, x):
        batch_size = x.shape[0]
        input_size = self.input_size
        other_size = self.other_size
        matmul_out = self.matmul_size[1]

        out = torch.empty((batch_size, matmul_out), dtype=torch.float32, device=x.device)

        BLOCK_X = 32
        BLOCK_O = 32
        BLOCK_W = 64

        rows_per_block = batch_size // BLOCK_X
        grid = (rows_per_block * (matmul_out // BLOCK_W),)

        _isin_matmul_kernel[grid](
            x, self.other, self.matmul_weight, out,
            batch_size, input_size, other_size, matmul_out,
            BLOCK_X=BLOCK_X, BLOCK_O=BLOCK_O, BLOCK_W=BLOCK_W,
        )
        return out
