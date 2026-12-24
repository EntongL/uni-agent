import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_clamp_logsoftmax_kernel(
    x_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # each program handles one row of output
    row = tl.program_id(0)
    # load x row: [K]
    x_val = tl.load(x_ptr + row * K + tl.arange(0, BLOCK_K))
    # compute y = x @ W.T + b  -> [BLOCK_N]
    acc = tl.zeros((BLOCK_N,), dtype=x_val.dtype)
    for k in range(0, K, BLOCK_K):
        w_val = tl.load(w_ptr + (k + tl.arange(0, BLOCK_K)) * N + tl.arange(0, BLOCK_N))
        acc += x_val * w_val
    # add linear bias
    lin_bias = tl.load(b_ptr + tl.arange(0, BLOCK_N))
    y = acc + lin_bias
    # clamp to [0, 1]
    y = tl.minimum(tl.maximum(y, 0.0), 1.0)
    # log_softmax along dim=1 (the N dimension)
    y_max = tl.max(y, axis=0)
    exp_y = tl.exp(y - y_max)
    sum_exp = tl.sum(exp_y, axis=0)
    log_softmax_val = tl.log(exp_y / sum_exp)
    # add extra bias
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
        BLOCK_N = N
        BLOCK_K = K
        grid = (M,)
        _linear_clamp_logsoftmax_kernel[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            M, N, K,
            BLOCK_M=BLOCK_N, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
