import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_linear_mean_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                             in_features, out_features,
                             BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr):
    # Each program handles one batch row, computing the full out_features
    # vector then reducing to a mean.
    row = tl.program_id(0)
    x_row = x_ptr + row * in_features

    # Load x row in tiles
    # in_features = 512, out_features = 256
    # Compute y = W @ x + b, where W is [out_features, in_features]
    # We accumulate over in_features dimension.
    acc = tl.zeros((BLOCK_OUT,), dtype=tl.float32)
    for i in range(0, in_features, BLOCK_IN):
        x_tile = tl.load(x_row + i + tl.arange(0, BLOCK_IN))
        # W tile: [BLOCK_OUT, BLOCK_IN]
        w_tile = tl.load(w_ptr + tl.arange(0, BLOCK_OUT)[:, None] * in_features
                         + (i + tl.arange(0, BLOCK_IN))[None, :])
        acc += tl.sum(w_tile * x_tile[None, :], axis=1)

    # Add bias
    bias = tl.load(b_ptr + tl.arange(0, BLOCK_OUT))
    y = acc + bias

    # SELU: alpha * exp(x) - alpha for x < 0, else x
    alpha = 1.0507009873554804934193349852946
    scale = 1.0507009873554804934193349852946
    # PyTorch selu: scale * (alpha * exp(x) - alpha) for x < 0, else scale * x
    # Actually PyTorch selu: x if x > 0 else alpha * (exp(x) - 1)
    # Let me check: F.selu default: alpha=1.6732632423543772, lambda=1.0507009873554805
    # selu(x) = lambda * x if x > 0 else lambda * alpha * (exp(x) - 1)
    selu_alpha = 1.6732632423543772
    selu_lambda = 1.0507009873554805
    result = tl.where(y > 0, selu_lambda * y, selu_lambda * selu_alpha * (tl.exp(y) - 1))

    # Mean over out_features
    mean_val = tl.sum(result) / out_features
    tl.store(out_ptr + row, mean_val)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Match reference: create the linear layer to get weights
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
        BLOCK_IN = 128
        BLOCK_OUT = 256
        grid = (x.shape[0],)
        _selu_linear_mean_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            self.in_features, self.out_features,
            BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT,
        )
        return out
