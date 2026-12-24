import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_linear_mean_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                             in_features, out_features,
                             BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr):
    row = tl.program_id(0)
    # accumulate over in_features in tiles
    acc = tl.zeros((BLOCK_OUT,), dtype=tl.float32)
    for in_off in range(0, in_features, BLOCK_IN):
        x_tile = tl.load(x_ptr + row * in_features + in_off + tl.arange(0, BLOCK_IN))
        w_tile = tl.load(w_ptr + (in_off + tl.arange(0, BLOCK_IN))[:, None] * out_features
                         + tl.arange(0, BLOCK_OUT)[None, :])
        acc += tl.sum(w_tile * x_tile[:, None], axis=0)
    bias = tl.load(b_ptr + tl.arange(0, BLOCK_OUT))
    y = acc + bias
    # selu
    alpha: tl.constexpr = 1.0507009873554804934193349852946
    scale: tl.constexpr = 1.0499331204640210855524687361332
    y = tl.where(y > 0, y, alpha * tl.exp(y) - alpha)
    y = scale * y
    # mean over out_features
    result = tl.sum(y) / out_features
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
        w = self.linear.weight
        b = self.linear.bias
        grid = (x.shape[0],)
        _selu_linear_mean_kernel[grid](
            x, w, b, out,
            self.in_features, self.out_features,
            BLOCK_IN=64, BLOCK_OUT=256,
        )
        return out
