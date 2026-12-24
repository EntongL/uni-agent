import torch
import triton
import triton.language as tl


@triton.jit
def _selu_linear_mean_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    in_features, out_features,
    BLOCK_K: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    row = tl.program_id(0)
    # W is [out_features, in_features] (nn.Linear layout)
    # y[j] = sum_k x[k] * W[j, k] + b[j]
    acc = tl.zeros([BLOCK_OUT], dtype=tl.float32)
    for k in range(0, in_features, BLOCK_K):
        x_tile = tl.load(x_ptr + row * in_features + k + tl.arange(0, BLOCK_K))
        # w_tile: [BLOCK_OUT, BLOCK_K] — W[j, k] at w_ptr + j * in_features + k
        w_rows = tl.arange(0, BLOCK_OUT)
        w_cols = tl.arange(0, BLOCK_K)
        w_tile = tl.load(w_ptr + w_rows[:, None] * in_features + (k + w_cols)[None, :])
        acc += tl.sum(w_tile * x_tile[None, :], axis=1)

    # Load bias
    b_tile = tl.load(b_ptr + tl.arange(0, BLOCK_OUT))
    y = acc + b_tile

    # Apply SELU
    scale = 1.0507009873554804934193349852946
    alpha = 1.6732632423543772848170429916717
    selu_y = tl.where(y < 0, scale * alpha * (tl.exp(y) - 1), scale * y)

    # Sum over out_features and store mean
    result = tl.sum(selu_y) / out_features
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = torch.nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
        batch = x.shape[0]
        BLOCK_OUT = self.out_features  # 256
        BLOCK_K = 64
        grid = (batch,)
        _selu_linear_mean_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            self.in_features, self.out_features,
            BLOCK_K=BLOCK_K,
            BLOCK_OUT=BLOCK_OUT,
        )
        return out
