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
):
    pid = tl.program_id(0)
    row_start = pid * BM
    rows = row_start + tl.arange(0, BM)
    row_mask = rows < batch_size

    # Load x tile: [BM, IN_FEATURES]
    x = tl.load(x_ptr + rows[:, None] * IN_FEATURES + tl.arange(0, IN_FEATURES)[None, :],
                mask=row_mask[:, None], other=0.0)

    # Load weight: [OUT_FEATURES, IN_FEATURES]
    w = tl.load(w_ptr + tl.arange(0, OUT_FEATURES)[:, None] * IN_FEATURES + tl.arange(0, IN_FEATURES)[None, :])

    # y = x @ w^T  -> [BM, OUT_FEATURES]
    y = tl.dot(x, tl.trans(w))

    # Add bias
    bias = tl.load(b_ptr + tl.arange(0, OUT_FEATURES))
    y = y + bias[None, :]

    # SELU
    selu = tl.where(y > 0, y, ALPHA * tl.exp(y) - ALPHA)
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
        grid = ((x.shape[0] + BM - 1) // BM,)
        _selu_linear_mean_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            x.shape[0],
            IN_FEATURES=self.in_features,
            OUT_FEATURES=self.out_features,
            BM=BM,
        )
        return out
