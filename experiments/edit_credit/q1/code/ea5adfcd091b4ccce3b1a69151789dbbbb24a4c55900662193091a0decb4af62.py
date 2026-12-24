import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_linear_expm1_kernel(x_ptr, w_ptr, b_ptr, out_ptr, M, N, K):
    pid = tl.program_id(0)
    row = pid
    for n in range(N):
        s = tl.zeros((1,), dtype=tl.float32)
        for k in range(K):
            a_val = tl.load(x_ptr + row * K + k)
            w_val = tl.load(w_ptr + n * K + k)
            s += a_val * w_val
        b_val = tl.load(b_ptr + n)
        y = s + b_val
        silu_y = y * tl.sigmoid(y)
        result = tl.exp(silu_y) - 1
        tl.store(out_ptr + row * N + n, result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        M, K = x.shape
        N = self.linear.weight.shape[0]
        out = torch.empty_like(x)
        grid = (M,)
        _silu_linear_expm1_kernel[grid](x, self.linear.weight, self.linear.bias, out, M, N, K)
        return out
