import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_matmul_mul_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                            batch_size, in_features, out_features):
    # Each program handles one row of the output (batch element).
    row = tl.program_id(0)
    # x is (batch_size, in_features); weight is (out_features, in_features)
    # result = x @ weight.T  -> (batch_size, out_features)
    # x_row: (in_features,)
    x_row = tl.load(x_ptr + row * in_features + tl.arange(0, in_features))
    # Compute dot with each output feature: weight[j] . x_row
    # out_features may not be power of 2; use a masked loop or a padded block.
    # out_features = 64 here, a power of 2.
    out_idx = tl.arange(0, out_features)
    # weight rows: (out_features, in_features)
    w = tl.load(weight_ptr + out_idx[:, None] * in_features + tl.arange(0, in_features)[None, :])
    # dot: (out_features,)
    result = tl.sum(w * x_row[None, :], axis=1)
    # triu: for a (batch, out_features) matrix, triu keeps elements where col >= row
    # row index is the batch index, col index is out_idx
    mask = out_idx >= row
    result = tl.where(mask, result, 0.0)
    bias = tl.load(bias_ptr + out_idx)
    out = result * bias
    tl.store(out_ptr + row * out_features + out_idx, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_features), device=x.device, dtype=x.dtype)
        grid = (x.shape[0],)
        _triu_matmul_mul_kernel[grid](
            x, self.weight, self.bias, out,
            x.shape[0], self.in_features, self.out_features,
        )
        return out
