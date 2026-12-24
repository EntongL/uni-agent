import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_matmul_kernel(X, Other, W, Out,
                         batch_size, input_size, other_size, matmul_size,
                         BLOCK_B: tl.constexpr, BLOCK_IN: tl.constexpr,
                         BLOCK_OUT: tl.constexpr):
    pid = tl.program_id(0)
    out_per_row = matmul_size
    rows_per_prog = (out_per_row + BLOCK_OUT - 1) // BLOCK_OUT
    b = pid // rows_per_prog
    out_tile = pid % rows_per_prog

    # load x row: [BLOCK_IN]
    in_off = tl.arange(0, BLOCK_IN)
    x = tl.load(X + b * input_size + in_off, mask=in_off < input_size, other=0.0)

    # isin: check membership in other
    o_off = tl.arange(0, BLOCK_IN)
    other = tl.load(Other + o_off, mask=o_off < other_size, other=-1.0)
    x_masked = tl.where(in_off < input_size, x, -1.0)
    eq = x_masked[:, None] == other[None, :]
    isin = tl.max(eq.to(tl.int32), axis=1).to(tl.float32)

    # matmul: isin [BLOCK_IN] @ W [input_size, matmul_size] -> [BLOCK_OUT]
    out_off = out_tile * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    acc = tl.zeros((BLOCK_OUT,), dtype=tl.float32)
    for i in range(0, input_size, BLOCK_IN):
        in_off2 = i + tl.arange(0, BLOCK_IN)
        a = tl.where(in_off2 < input_size, isin, 0.0)
        w = tl.load(W + in_off2[:, None] * matmul_size + out_off[None, :],
                    mask=(in_off2 < input_size)[:, None] & (out_off < matmul_size)[None, :],
                    other=0.0)
        acc += tl.sum(a[:, None] * w, axis=0)

    tl.store(Out + b * matmul_size + out_off, acc, mask=out_off < matmul_size)


class ModelNew(nn.Module):
    def __init__(self, input_size, other_size, matmul_size):
        super().__init__()
        self.input_size = input_size
        self.other_size = other_size if isinstance(other_size, int) else other_size[0]
        self.matmul_size = matmul_size[0]
        self.other = nn.Parameter(torch.randn(self.other_size))
        self.matmul_weight = nn.Parameter(torch.randn(input_size, self.matmul_size))

    def forward(self, x):
        out = torch.empty((x.shape[0], self.matmul_size), dtype=torch.float32, device=x.device)
        grid = (x.shape[0],)
        _isin_matmul_kernel[grid](
            x, self.other, self.matmul_weight, out,
            x.shape[0], self.input_size, self.other_size, self.matmul_size,
            BLOCK_B=1, BLOCK_IN=self.input_size, BLOCK_OUT=self.matmul_size,
        )
        return out
