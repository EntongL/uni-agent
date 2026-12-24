import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_matmul_mul_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                             batch_size, in_features, out_features,
                             BLOCK_I: tl.constexpr, BLOCK_O: tl.constexpr):
    batch = tl.program_id(0)
    o_block = tl.program_id(1)

    i_off = tl.arange(0, BLOCK_I)
    o_off = o_block * BLOCK_O + tl.arange(0, BLOCK_O)

    x = tl.load(x_ptr + batch * in_features + i_off)
    # weight is (out_features, in_features); we need weight.t() -> (in_features, out_features)
    w = tl.load(weight_ptr + o_off * in_features + i_off[:, None])
    # w is (BLOCK_I, BLOCK_O)
    result = tl.sum(x[:, None] * w, axis=0)  # (BLOCK_O,)

    # triu mask: keep where out index >= in index. Since result is per out column,
    # triu of (batch, out_features) means for each out column j, keep if j >= i for the row.
    # Actually triu is applied to the (batch, out_features) result matrix.
    # The result matrix is (batch_size, out_features). triu keeps elements where col >= row.
    # But batch_size=16, out_features=64. The matrix is 16x64, not square.
    # torch.triu on non-square: keeps elements where col_index >= row_index.
    # So for row r (0..15) and col c (0..63), keep if c >= r.
    # Since we compute per batch (row) and per out (col), mask is o_off >= batch
    mask = o_off >= batch
    result = tl.where(mask, result, 0.0)

    bias = tl.load(bias_ptr + o_off)
    out = result * bias
    tl.store(out_ptr + batch * out_features + o_off, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_features), device=x.device, dtype=x.dtype)
        BLOCK_I = 4  # next power of 2 >= in_features=3
        BLOCK_O = 64
        grid = (x.shape[0], self.out_features // BLOCK_O)
        _triu_matmul_mul_kernel[grid](
            x, self.weight, self.bias, out,
            x.shape[0], self.in_features, self.out_features,
            BLOCK_I=BLOCK_I, BLOCK_O=BLOCK_O,
        )
        return out
