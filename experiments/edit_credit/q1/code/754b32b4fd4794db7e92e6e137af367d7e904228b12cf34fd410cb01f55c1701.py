import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_clamp_logsoftmax_kernel(
    x_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
    M, N, K,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    # load x row: [BLOCK_K]
    x_val = tl.load(x_ptr + row * K + tl.arange(0, BLOCK_K))
    # load W: [BLOCK_K, BLOCK_N]
    w_val = tl.load(w_ptr + tl.arange(0, BLOCK_K)[:, None] * N + tl.arange(0, BLOCK_N)[None, :])
    # y = x @ W.T + b
    y = tl.sum(x_val[:, None] * w_val, axis=0)
    lin_bias = tl.load(b_ptr + tl.arange(0, BLOCK_N))
    y = y + lin_bias
    # clamp to [0, 1]
    y = tl.minimum(tl.maximum(y, 0.0), 1.0)
    # log_softmax along dim=1
    y_max = tl.max(y, axis=0)
    exp_y = tl.exp(y - y_max)
    sum_exp = tl.sum(exp_y, axis=0)
    log_softmax_val = tl.log(exp_y / sum_exp)
    extra_bias = tl.load(bias_ptr + tl.arange(0, BLOCK_N))
    result = log_softmax_val + extra_bias
    tl.store(out_ptr + row * N + tl.arange(0, BLOCK_N), result)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias_shape: tuple):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape[0], self.linear.out_features, dtype=x.dtype, device=x.device)
        M = x.shape[0]
        N = self.linear.out_features
        K = self.linear.in_features
        grid = (M,)
        _linear_clamp_logsoftmax_kernel[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            M, N, K,
            BLOCK_N=N, BLOCK_K=K,
        )
        return out
