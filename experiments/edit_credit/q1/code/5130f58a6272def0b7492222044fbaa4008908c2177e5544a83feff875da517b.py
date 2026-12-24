import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M,
    N: tl.constexpr, K: tl.constexpr,
):
    # x: [M, K], w1: [N, K], b1: [N], w2: [1, N], b2: [1]
    # hidden[m, n] = tanh(sum_k x[m,k]*w1[n,k] + b1[n]) / 2
    # out[m] = sum_n hidden[m,n] * w2[n] + b2[0]
    m = tl.program_id(0)
    if m < M:
        # load x[m, :] -> [K]
        offs_k = tl.arange(0, K)
        x_row = tl.load(x_ptr + m * K + offs_k)
        # load w1: [N, K]
        offs_n = tl.arange(0, N)
        w1_all = tl.load(w1_ptr + offs_n[:, None] * K + offs_k[None, :])
        # hidden[n] = sum_k x_row[k] * w1[n, k] + b1[n]
        pre = tl.sum(x_row[None, :] * w1_all, axis=1)
        b1_val = tl.load(b1_ptr + offs_n)
        hidden = tl.math.tanh(pre + b1_val) / 2
        # out[m] = sum_n hidden[n] * w2[n] + b2[0]
        w2_val = tl.load(w2_ptr + offs_n)
        b2_val = tl.load(b2_ptr)
        result = tl.sum(hidden * w2_val) + b2_val
        tl.store(out_ptr + m, result)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.input_layer = nn.Linear(input_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, 1)

    def forward(self, x):
        w1 = self.input_layer.weight
        b1 = self.input_layer.bias
        w2 = self.output_layer.weight
        b2 = self.output_layer.bias
        M = x.shape[0]
        N = self.hidden_size
        K = self.input_size
        out = torch.empty(M, 1, device=x.device, dtype=torch.float32)
        grid = (M,)
        _fused_kernel[grid](x, w1, b1, w2, b2, out, M, N=N, K=K)
        return out
