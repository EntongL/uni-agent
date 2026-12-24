import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_linear_mean_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    in_features, out_features,
):
    row = tl.program_id(0)

    # Compute y = x @ W.T + b for this row, then selu, then mean
    # W is (out_features, in_features), so W.T is (in_features, out_features)
    # y[j] = sum_k x[k] * W[j][k] + b[j]

    # Load x row: (in_features,)
    x_vals = tl.load(x_ptr + row * in_features + tl.arange(0, in_features))

    # Compute all outputs: for each j in out_features
    # y[j] = dot(x, W[j]) + b[j]
    # We'll loop over out_features in tiles
    total = 0.0
    for j_start in range(0, out_features, 64):
        j_idx = j_start + tl.arange(0, 64)
        j_mask = j_idx < out_features
        # W[j_idx] is (64, in_features)
        w_tile = tl.load(w_ptr + j_idx[:, None] * in_features + tl.arange(0, in_features)[None, :],
                          mask=j_mask[:, None], other=0.0)
        # y_tile = w_tile @ x_vals + b[j_idx]
        y_tile = tl.sum(w_tile * x_vals[None, :], axis=1)
        b_tile = tl.load(b_ptr + j_idx, mask=j_mask, other=0.0)
        y_tile = y_tile + b_tile
        # selu: if y > 0: y else: alpha * exp(y) - alpha
        alpha = 1.6732632423543772
        scale = 1.0507009873554805
        selu_tile = tl.where(y_tile > 0, y_tile, alpha * tl.exp(y_tile) - alpha)
        selu_tile = scale * selu_tile
        total += tl.sum(selu_tile, axis=0)

    result = total / out_features
    tl.store(out_ptr + row, result)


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

        _selu_linear_mean_kernel[grid](
            x, weight, bias, out,
            in_features, out_features,
        )
        return out
