import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_sigmoid_sigmoid_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # each program computes a BLOCK_M x BLOCK_N tile of output
    pid = tl.program_id(0)
    num_n = N // BLOCK_N
    pid_m = pid // num_n
    pid_n = pid % num_n

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x_mask = rm < M
    w_mask = rn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K, BLOCK_K):
        a = tl.load(x_ptr + rm[:, None] * K + (k + tl.arange(0, BLOCK_K))[None, :], mask=x_mask[:, None], other=0.0)
        bmat = tl.load(w_ptr + rn[:, None] * K + (k + tl.arange(0, BLOCK_K))[None, :], mask=w_mask[:, None], other=0.0)
        acc += tl.dot(a, tl.trans(bmat))

    bias = tl.load(b_ptr + rn, mask=w_mask, other=0.0)
    result = acc + bias[None, :]
    result = tl.sigmoid(result)
    result = tl.sigmoid(result)
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], result, mask=x_mask[:, None] & w_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty(x.shape[0], self.linear.out_features, device=x.device, dtype=x.dtype)
        M, K = x.shape
        N = self.linear.out_features
        BLOCK_M = 32
        BLOCK_N = 64
        BLOCK_K = 32
        grid = ((M // BLOCK_M) * (N // BLOCK_N),)
        _linear_sigmoid_sigmoid_kernel[grid](x, self.linear.weight, self.linear.bias, out, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K)
        return out
