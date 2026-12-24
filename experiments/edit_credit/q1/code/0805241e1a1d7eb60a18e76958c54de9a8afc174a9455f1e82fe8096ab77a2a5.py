import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr, y_ptr,
                        K, M, N,
                        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # Reference semantics:
    #   h = x @ W1.T + b1        # W1: [M, K]
    #   h = tanh(h)
    #   y = h @ W2.T + b2        # W2: [N, M]
    #   out = (y > 0) & (y < 1)  # boolean
    # x: [K], W1: [M, K], b1: [M], W2: [N, M], b2: [N]
    # out: [N] bool (the reference logical_and result)
    # y:   [N] float (fc2 pre-mask value, returned alongside for float checking)
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    # ---- fc1: h[m] = sum_k x[k] * W1[m, k] + b1[m]  (M <= BLOCK_K) ----
    offs_m = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    x = tl.load(x_ptr + offs_m, mask=mask_m, other=0.0)
    w1 = tl.load(w1_ptr + offs_m[:, None] * K + offs_m[None, :],
                 mask=mask_m[:, None] & mask_m[None, :], other=0.0)
    h = tl.sum(w1 * x[None, :], axis=1)  # [BLOCK_K]
    b1 = tl.load(b1_ptr + offs_m, mask=mask_m, other=0.0)
    h = h + b1
    h = tl.math.tanh(h)

    # ---- fc2: y[n] = sum_m h[m] * W2[n, m] + b2[n] ----
    w2 = tl.load(w2_ptr + offs_n[:, None] * M + offs_m[None, :],
                 mask=mask_n[:, None] & mask_m[None, :], other=0.0)
    y = tl.sum(w2 * h[None, :], axis=1)
    b2 = tl.load(b2_ptr + offs_n, mask=mask_n, other=0.0)
    y = y + b2

    yf = y.to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + offs_n, yf, mask=mask_n)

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
        dt = self.fc2.weight.dtype
        out = torch.empty((N,), device=dev, dtype=torch.bool)
        y = torch.empty((N,), device=dev, dtype=dt)

        BLOCK_K = triton.next_power_of_2(max(M, 1))
        BLOCK_N = 32
        grid = (triton.cdiv(N, BLOCK_N),)
        _linear_tanh_kernel[grid](x, self.fc1.weight, self.fc1.bias,
                                  self.fc2.weight, self.fc2.bias, out, y,
                                  K, M, N,
                                  BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
                                  num_warps=4)
        return out, y
