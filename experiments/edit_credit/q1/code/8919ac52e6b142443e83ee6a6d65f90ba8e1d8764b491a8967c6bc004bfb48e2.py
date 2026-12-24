import torch
import torch.nn as nn
import triton
import triton.language as tl


ALPHA: tl.constexpr = 1.6732632423543772
SCALE: tl.constexpr = 1.0507009873554805


@triton.jit
def _selu_linear_mean_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size,
    IN_FEATURES: tl.constexpr,
    OUT_FEATURES: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    row_start = pid * BM
    rows = row_start + tl.arange(0, BM)
    row_mask = rows < batch_size

    # Accumulator for the dot product: [BM, OUT_FEATURES]
    acc = tl.zeros((BM, OUT_FEATURES), dtype=tl.float32)

    # Loop over in_features in tiles of BK
    for k_start in range(0, IN_FEATURES, BK):
        k_cols = k_start + tl.arange(0, BK)
        # Load x tile: [BM, BK]
        x_tile = tl.load(x_ptr + rows[:, None] * IN_FEATURES + k_cols[None, :],
                         mask=row_mask[:, None], other=0.0)
        # Load w tile: [OUT_FEATURES, BK]
        w_tile = tl.load(w_ptr + tl.arange(0, OUT_FEATURES)[:, None] * IN_FEATURES + k_cols[None, :])
        # Accumulate: acc += x_tile @ w_tile^T
        acc += tl.dot(x_tile, tl.trans(w_tile))

    # Add bias
    bias = tl.load(b_ptr + tl.arange(0, OUT_FEATURES))
    acc = acc + bias[None, :]

    # SELU
    selu = tl.where(acc > 0, acc, ALPHA * tl.exp(acc) - ALPHA)
    selu = SCALE * selu

    # Mean over dim=1 (OUT_FEATURES)
    result = tl.sum(selu, axis=1) / OUT_FEATURES

    tl.store(out_ptr + rows, result, mask=row_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
        BM = 32
        BK = 64
        grid = ((x.shape[0] + BM - 1) // BM,)
        _selu_linear_mean_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            x.shape[0],
            IN_FEATURES=self.in_features,
            OUT_FEATURES=self.out_features,
            BM=BM,
            BK=BK,
        )
        return out
