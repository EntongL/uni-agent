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
    # Load x row: [in_features]
    # Compute y[j] = sum_k x[k] * W[j, k] + b[j]
    # W is [out_features, in_features] (nn.Linear layout)
    acc = tl.zeros([BLOCK_OUT], dtype=tl.float32)
    for k in range(0, in_features, BLOCK_K):
        x_tile = tl.load(x_ptr + row * in_features + k + tl.arange(0, BLOCK_K))
        # w_tile: [BLOCK_OUT, BLOCK_K]
        w_tile = tl.load(w_ptr + tl.arange(0, BLOCK_OUT) * in_features + k + tl.arange(0, BLOCK_K))
        acc += tl.sum(w_tile * x_tile[None, :], axis=1)

    # Load bias
    b_tile = tl.load(b_ptr + tl.arange(0, BLOCK_OUT))
    y = acc + b_tile

    # Apply SELU
    scale = 1.0507009873554804934193349852946
    alpha = 1.6732632423543772848170429916717
    selu_y = tl.where(y < 0, scale * alpha * (tl.exp(y) - 1), scale * y)

    # Sum over this block of out_features
    partial_sum = tl.sum(selu_y)

    # Atomic add to output
    tl.atomic_add(out_ptr + row, partial_sum)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = torch.nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.zeros(x.shape[0], dtype=torch.float32, device=x.device)
        batch = x.shape[0]
        BLOCK_OUT = self.out_features  # 256, fits in one block
        BLOCK_K = 64
        grid = (batch,)
        _selu_linear_mean_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            self.in_features, self.out_features,
            BLOCK_K=BLOCK_K,
            BLOCK_OUT=BLOCK_OUT,
        )
        out = out / self.out_features
        return out
