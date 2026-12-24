import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_matmul_mul_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                            batch_size, in_features, out_features,
                            BM: tl.constexpr, BN: tl.constexpr,
                            IN_FEATURES: tl.constexpr, OUT_FEATURES: tl.constexpr):
    pid = tl.program_id(0)
    rows = tl.program_id(1)

    # Each program handles a tile of BM rows x BN cols
    row_start = rows * BM
    col_start = pid * BN

    # Load x tile: [BM, IN_FEATURES]
    x_rows = row_start + tl.arange(0, BM)
    x_cols = tl.arange(0, IN_FEATURES)
    x_mask = x_rows < batch_size
    x_tile = tl.load(x_ptr + x_rows[:, None] * IN_FEATURES + x_cols[None, :],
                     mask=x_mask[:, None], other=0.0)

    # Load weight tile: weight is [out_features, in_features], we need [BN, IN_FEATURES]
    w_rows = col_start + tl.arange(0, BN)
    w_mask = w_rows < OUT_FEATURES
    w_tile = tl.load(weight_ptr + w_rows[:, None] * IN_FEATURES + x_cols[None, :],
                     mask=w_mask[:, None], other=0.0)

    # matmul: [BM, IN_FEATURES] x [IN_FEATURES, BN] -> [BM, BN]
    result = tl.dot(x_tile, tl.trans(w_tile))

    # Apply triu mask: keep only upper triangle (row <= col in global coords)
    global_rows = row_start + tl.arange(0, BM)
    global_cols = col_start + tl.arange(0, BN)
    triu_mask = global_rows[:, None] <= global_cols[None, :]

    # Load bias: [BN]
    bias_tile = tl.load(bias_ptr + col_start + tl.arange(0, BN),
                        mask=w_mask, other=0.0)

    # Apply bias multiplication and triu mask
    result = result * bias_tile[None, :]
    result = tl.where(triu_mask, result, 0.0)

    # Store
    out_mask = (x_rows < batch_size)[:, None] & w_mask[None, :]
    tl.store(out_ptr + x_rows[:, None] * OUT_FEATURES + global_cols[None, :],
             result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size = x.shape[0]
        out = torch.empty((batch_size, self.out_features), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 64
        grid = (self.out_features // BN, (batch_size + BM - 1) // BM)
        _triu_matmul_mul_kernel[grid](
            x, self.weight, self.bias, out,
            batch_size, self.in_features, self.out_features,
            BM=BM, BN=BN,
            IN_FEATURES=self.in_features, OUT_FEATURES=self.out_features,
        )
        return out
