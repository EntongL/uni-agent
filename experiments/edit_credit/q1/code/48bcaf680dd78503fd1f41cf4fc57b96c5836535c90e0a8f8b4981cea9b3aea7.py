import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                        K, M, N,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Reference semantics (single-vector x):
    #   h = x @ W1.T + b1        # x:[K], W1:[M,K] -> h:[M]
    #   h = tanh(h)
    #   y = h @ W2.T + b2        # h:[M], W2:[N,M] -> y:[N]
    #   out = (y > 0) & (y < 1)  # bool, shape [N]
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    # ---- fc1: h[m] = sum_k x[k] * W1[m, k] + b1[m] ----
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    x = tl.load(x_ptr + offs_m, mask=mask_m, other=0.0)
    # W1 is [M, K]; W1[m, k] lives at w1_ptr[m * K + k]
    w1 = tl.load(w1_ptr + offs_m[:, None] * K + offs_m[None, :],
                 mask=mask_m[:, None] & mask_m[None, :], other=0.0)
    h = tl.sum(w1 * x[None, :], axis=1)  # [BLOCK_M]
    b1 = tl.load(b1_ptr + offs_m, mask=mask_m, other=0.0)
    h = h + b1
    h = tl.math.tanh(h)

    # ---- fc2: y[n] = sum_m h[m] * W2[n, m] + b2[n] ----
    # W2 is [N, M]; W2[n, m] lives at w2_ptr[n * M + m]
    w2 = tl.load(w2_ptr + offs_n[:, None] * M + offs_m[None, :],
                 mask=mask_n[:, None] & mask_m[None, :], other=0.0)
    y = tl.sum(w2 * h[None, :], axis=1)  # [BLOCK_N]
    b2 = tl.load(b2_ptr + offs_n, mask=mask_n, other=0.0)
    y = y + b2

    res = (y > 0.0) & (y < 1.0)
    tl.store(out_ptr + offs_n, res, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, input_size, intermediate_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, intermediate_size)
        self.tanh = nn.Tanh()
        self.fc2 = nn.Linear(intermediate_size, input_size)

    def forward(self, x):
        x = x.contiguous()
        K = x.shape[0]
        M = self.fc1.weight.shape[0]
        N = self.fc2.weight.shape[0]
        dev = x.device

        out = torch.empty((N,), device=dev, dtype=torch.bool)

        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = 32
        grid = (triton.cdiv(N, BLOCK_N),)
        _linear_tanh_kernel[grid](x, self.fc1.weight, self.fc1.bias,
                                  self.fc2.weight, self.fc2.bias, out,
                                  K, M, N,
                                  BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                                  num_warps=4)
        return out
