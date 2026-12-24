import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_selu_mean_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    in_features, out_features,
):
    # grid: (batch_size,)
    # Each program: one batch element, compute full linear + selu + mean
    row = tl.program_id(0)

    alpha = 1.6732632423543772848170429916717
    scale = 1.0507009873554804934193349852946

    # Load full row of x: [in_features]
    # in_features = 512, so we load in chunks
    # We'll compute the full output vector [out_features] then mean it

    # Process output in chunks of 256 (full out_features)
    # out_features = 256
    out_idx = tl.arange(0, 256)
    out_mask = out_idx < out_features

    # Load bias: [256]
    bias = tl.load(b_ptr + out_idx, mask=out_mask, other=0.0)

    # Compute y = x @ W^T + b for this row
    # y[out_idx] = sum_k x[k] * W[out_idx, k] + b[out_idx]
    acc = tl.zeros((256,), dtype=tl.float32)
    for k_start in range(0, in_features, 128):
        k_idx = k_start + tl.arange(0, 128)
        k_mask = k_idx < in_features
        # x_vals: [128]
        x_vals = tl.load(
            x_ptr + row * in_features + k_idx,
            mask=k_mask,
            other=0.0,
        )
        # w_vals: [256, 128]
        w_vals = tl.load(
            w_ptr + out_idx[:, None] * in_features + k_idx[None, :],
            mask=out_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        # acc += sum(x_vals[None, :] * w_vals, axis=1) => [256]
        acc += tl.sum(x_vals[None, :] * w_vals, axis=1)

    acc += bias

    # SELU
    neg_mask = acc < 0
    selu_neg = scale * (alpha * tl.exp(acc) - 1.0)
    selu_pos = scale * acc
    result = tl.where(neg_mask, selu_neg, selu_pos)

    # Mean over out_features
    row_mean = tl.sum(result, axis=0) / out_features

    tl.store(out_ptr + row, row_mean)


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

        grid = (batch_size,)

        _linear_selu_mean_kernel[grid](
            x, weight, bias, out,
            in_features, out_features,
        )
        return out
