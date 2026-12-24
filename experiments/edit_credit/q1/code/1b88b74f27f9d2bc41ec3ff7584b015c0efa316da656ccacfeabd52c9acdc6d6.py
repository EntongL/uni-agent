import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
    M, N, K,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    # compute full row: y[n] = sum_k x[k] * W[n, k] + b[n]
    # then clamp, log_softmax, add bias
    # store y in two halves to keep block size small
    y0 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
    y1 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K, BLOCK_K):
        x_val = tl.load(x_ptr + row * K + k + tl.arange(0, BLOCK_K))
        w0 = tl.load(w_ptr + tl.arange(0, BLOCK_N)[None, :] * K + k + tl.arange(0, BLOCK_K)[:, None])
        w1 = tl.load(w_ptr + (BLOCK_N + tl.arange(0, BLOCK_N))[None, :] * K + k + tl.arange(0, BLOCK_K)[:, None])
        y0 += tl.sum(x_val[:, None] * w0, axis=0)
        y1 += tl.sum(x_val[:, None] * w1, axis=0)
    b0 = tl.load(b_ptr + tl.arange(0, BLOCK_N))
    b1 = tl.load(b_ptr + BLOCK_N + tl.arange(0, BLOCK_N))
    y0 = tl.minimum(tl.maximum(y0 + b0, 0.0), 1.0)
    y1 = tl.minimum(tl.maximum(y1 + b1, 0.0), 1.0)
    # log_softmax over full row (2 * BLOCK_N)
    row_max = tl.maximum(tl.max(y0, axis=0), tl.max(y1, axis=0))
    exp0 = tl.exp(y0 - row_max)
    exp1 = tl.exp(y1 - row_max)
    sum_exp = tl.sum(exp0, axis=0) + tl.sum(exp1, axis=0)
    result0 = tl.log(exp0 / sum_exp) + tl.load(bias_ptr + tl.arange(0, BLOCK_N))
    result1 = tl.log(exp1 / sum_exp) + tl.load(bias_ptr + BLOCK_N + tl.arange(0, BLOCK_N))
    tl.store(out_ptr + row * N + tl.arange(0, BLOCK_N), result0)
    tl.store(out_ptr + row * N + BLOCK_N + tl.arange(0, BLOCK_N), result1)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias_shape: tuple):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        N = self.linear.out_features
        K = self.linear.in_features
        out = torch.empty(M, N, dtype=x.dtype, device=x.device)
        grid = (M,)
        _fused_kernel[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            M, N, K,
            BLOCK_N=256, BLOCK_K=16,
        )
        return out
