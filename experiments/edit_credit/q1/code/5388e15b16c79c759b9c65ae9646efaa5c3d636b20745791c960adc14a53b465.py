import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_linear_mean_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                             in_features, out_features,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one batch row
    row = pid
    # compute y = selu(x @ W^T + b), then mean over out_features
    # W is (out_features, in_features), so y[j] = sum_i x[i] * W[j, i] + b[j]
    acc = tl.zeros((BN,), dtype=tl.float32)
    for k_start in range(0, in_features, BK):
        k_offsets = k_start + tl.arange(0, BK)
        x_mask = k_offsets < in_features
        x_tile = tl.load(x_ptr + row * in_features + k_offsets, mask=x_mask, other=0.0)
        # W tile: (BN, BK)
        n_offsets = tl.arange(0, BN)
        w_tile = tl.load(w_ptr + n_offsets[:, None] * in_features + k_offsets[None, :],
                         mask=x_mask[None, :], other=0.0)
        acc += tl.sum(w_tile * x_tile[None, :], axis=1)
    n_offsets = tl.arange(0, BN)
    b_tile = tl.load(b_ptr + n_offsets)
    y = acc + b_tile
    # selu
    alpha = 1.6732632423543772
    scale = 1.0507009873554805
    y = tl.where(y > 0, y, alpha * (tl.exp(y) - 1))
    y = scale * y
    result = tl.sum(y) / out_features
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
        BM = 1
        BN = 256
        BK = 64
        grid = (x.shape[0],)
        _selu_linear_mean_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            self.in_features, self.out_features,
            BM=BM, BN=BN, BK=BK,
        )
        return out
