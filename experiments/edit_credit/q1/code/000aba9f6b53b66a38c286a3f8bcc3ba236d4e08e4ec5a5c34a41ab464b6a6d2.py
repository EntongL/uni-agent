import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_linear_mean_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    IN_FEATURES: tl.constexpr,
    OUT_FEATURES: tl.constexpr,
):
    row = tl.program_id(0)

    # For each output feature j, compute y[j] = sum_k x[k] * W[j][k] + b[j]
    # Then apply selu and accumulate for mean
    # Tile both dimensions to keep register usage low
    K_TILE: tl.constexpr = 64
    J_TILE: tl.constexpr = 32

    total = 0.0
    for j_start in range(0, OUT_FEATURES, J_TILE):
        j_idx = j_start + tl.arange(0, J_TILE)
        j_mask = j_idx < OUT_FEATURES

        # Accumulate dot product for this tile of outputs
        y_tile = tl.zeros((J_TILE,), dtype=tl.float32)
        for k_start in range(0, IN_FEATURES, K_TILE):
            k_idx = k_start + tl.arange(0, K_TILE)
            k_mask = k_idx < IN_FEATURES
            # Load x tile: (K_TILE,)
            x_tile = tl.load(x_ptr + row * IN_FEATURES + k_idx, mask=k_mask, other=0.0)
            # Load W tile: (J_TILE, K_TILE)
            w_tile = tl.load(w_ptr + j_idx[:, None] * IN_FEATURES + k_idx[None, :],
                             mask=j_mask[:, None] & k_mask[None, :], other=0.0)
            # Accumulate: y_tile += sum(w_tile * x_tile, axis=1)
            y_tile += tl.sum(w_tile * x_tile[None, :], axis=1)

        # Add bias
        b_tile = tl.load(b_ptr + j_idx, mask=j_mask, other=0.0)
        y_tile = y_tile + b_tile

        # Apply selu
        alpha = 1.6732632423543772
        scale = 1.0507009873554805
        selu_tile = tl.where(y_tile > 0, y_tile, alpha * tl.exp(y_tile) - alpha)
        selu_tile = scale * selu_tile

        total += tl.sum(selu_tile, axis=0)

    result = total / OUT_FEATURES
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
            IN_FEATURES=in_features,
            OUT_FEATURES=out_features,
        )
        return out
