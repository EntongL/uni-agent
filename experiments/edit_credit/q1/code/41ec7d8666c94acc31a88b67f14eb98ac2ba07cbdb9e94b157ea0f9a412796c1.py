import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_linear_mean_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_features, out_features,
    BM: tl.constexpr, BN: tl.constexpr,
):
    # grid: (out_features // BN, batch_size // BM)
    out_block = tl.program_id(0)
    batch_block = tl.program_id(1)

    # row indices for this batch block
    rows = batch_block * BM + tl.arange(0, BM)
    row_mask = rows < batch_size

    # column indices for this out block
    cols = out_block * BN + tl.arange(0, BN)
    col_mask = cols < out_features

    # accumulate y = x @ W^T + b
    # x: [batch, in_features], W: [out_features, in_features]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, in_features, 32):
        k_idx = k_start + tl.arange(0, 32)
        k_mask = k_idx < in_features
        # load x tile: [BM, 32]
        x_tile = tl.load(
            x_ptr + rows[:, None] * in_features + k_idx[None, :],
            mask=row_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        # load W tile: [BN, 32]  (W is [out_features, in_features])
        w_tile = tl.load(
            w_ptr + cols[:, None] * in_features + k_idx[None, :],
            mask=col_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        acc += tl.dot(x_tile, tl.trans(w_tile))

    # add bias
    bias = tl.load(b_ptr + cols, mask=col_mask, other=0.0)
    acc += bias[None, :]

    # SELU: alpha * exp(x) for x < 0, x for x >= 0
    alpha = 1.0507009873554804934193349852946
    scale = 1.0507009873554804934193349852946
    # selu = scale * (alpha * exp(x) - 1) for x < 0, else scale * x
    neg_mask = acc < 0
    selu_neg = scale * (alpha * tl.exp(acc) - 1.0)
    selu_pos = scale * acc
    result = tl.where(neg_mask, selu_neg, selu_pos)

    # mean over dim=1 (out_features dimension)
    # sum over cols, divide by out_features
    row_sum = tl.sum(result, axis=1)
    row_mean = row_sum / out_features

    # store: out is [batch_size]
    tl.store(
        out_ptr + rows,
        row_mean,
        mask=row_mask,
    )


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        batch_size = x.shape[0]
        out_features = self.out_features
        in_features = self.in_features

        out = torch.empty(batch_size, dtype=torch.float32, device=x.device)

        BM = 32
        BN = 64
        grid = (out_features // BN, batch_size // BM)

        _selu_linear_mean_kernel[grid](
            x, weight, bias, out,
            batch_size, in_features, out_features,
            BM=BM, BN=BN,
        )
        return out
