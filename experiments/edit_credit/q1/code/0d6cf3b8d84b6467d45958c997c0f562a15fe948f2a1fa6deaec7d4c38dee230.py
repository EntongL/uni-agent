import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_matmul_kernel(X, Other, W, Out,
                         input_size, other_size, out_size,
                         BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr):
    b = tl.program_id(0)

    # load x row: [BLOCK_IN]
    in_off = tl.arange(0, BLOCK_IN)
    x = tl.load(X + b * input_size + in_off, mask=in_off < input_size, other=-1.0)

    # isin: check membership in other
    o_off = tl.arange(0, BLOCK_IN)
    other = tl.load(Other + o_off, mask=o_off < other_size, other=-2.0)
    eq = x[:, None] == other[None, :]
    isin = tl.max(eq.to(tl.int32), axis=1).to(tl.float32)

    # matmul: isin [BLOCK_IN] @ W [input_size, out_size] -> [BLOCK_OUT]
    out_off = tl.arange(0, BLOCK_OUT)
    acc = tl.zeros((BLOCK_OUT,), dtype=tl.float32)
    for i in range(0, input_size, BLOCK_IN):
        in_off2 = i + tl.arange(0, BLOCK_IN)
        a = tl.where(in_off2 < input_size, isin, 0.0)
        w = tl.load(W + in_off2[:, None] * out_size + out_off[None, :],
                    mask=(in_off2 < input_size)[:, None] & (out_off < out_size)[None, :],
                    other=0.0)
        acc += tl.sum(a[:, None] * w, axis=0)

    tl.store(Out + b * out_size + out_off, acc, mask=out_off < out_size)


class ModelNew(nn.Module):
    def __init__(self, input_size, other_size, matmul_size):
        super().__init__()
        self.input_size = input_size
        self.other_size = other_size if isinstance(other_size, int) else other_size[0]
        self.out_size = matmul_size[1]
        self.other = nn.Parameter(torch.randn(self.other_size))
        self.matmul_weight = nn.Parameter(torch.randn(input_size, self.out_size))

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_size), dtype=torch.float32, device=x.device)
        grid = (x.shape[0],)
        _isin_matmul_kernel[grid](
            x, self.other, self.matmul_weight, out,
            self.input_size, self.other_size, self.out_size,
            BLOCK_IN=self.input_size, BLOCK_OUT=self.out_size,
        )
        return out
