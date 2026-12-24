import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_linear_mean_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_features, out_features,
    BM: tl.constexpr,
):
    # grid: (batch_size // BM,)
    # Each program handles BM rows, all out_features columns
    batch_block = tl.program_id(0)

    rows = batch_block * BM + tl.arange(0, BM)
    row_mask = rows < batch_size

    alpha = 1.6732632423543772848170429916717
    scale = 1.0507009873554804934193349852946

    # For each output column, compute sum over in_features
    # We process out_features in chunks to keep register usage manageable
    total_sum = tl.zeros((BM,), dtype=tl.float32)

    for out_start in range(0, out_features, 32):
        out_cols = out_start + tl.arange(0, 32)
        out_mask = out_cols < out_features

        # Load bias for these output columns: [32]
        bias = tl.load(b_ptr + out_cols, mask=out_mask, other=0.0)

        # Accumulate dot product for each (row, out_col) pair
        # acc[BM, 32]
        acc = tl.zeros((BM, 32), dtype=tl.float32)
        for k_start in range(0, in_features, 64):
            k_idx = k_start + tl.arange(0, 64)
            k_mask = k_idx < in_features
            # x_tile: [BM, 64]
            x_tile = tl.load(
                x_ptr + rows[:, None] * in_features + k_idx[None, :],
                mask=row_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            # w_tile: [32, 64]  (W is [out_features, in_features])
            w_tile = tl.load(
                w_ptr + out_cols[:, None] * in_features + k_idx[None, :],
                mask=out_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            # acc += x_tile @ w_tile^T  => [BM, 32]
            acc += tl.dot(x_tile, tl.trans(w_tile))

        # Add bias: [BM, 32]
        acc += bias[None, :]

        # SELU
        neg_mask = acc < 0
        selu_neg = scale * (alpha * tl.exp(acc) - 1.0)
        selu_pos = scale * acc
        result = tl.where(neg_mask, selu_neg, selu_pos)

        # Sum over out_cols axis: [BM]
        total_sum += tl.sum(result, axis=1)

    row_mean = total_sum / out_features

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
        grid = (batch_size // BM,)

        _selu_linear_mean_kernel[grid](
            x, weight, bias, out,
            batch_size, in_features, out_features,
            BM=BM,
        )
        return out
