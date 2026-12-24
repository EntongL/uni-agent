import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_sigmoid_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    x = tl.load(x_ptr + off, mask=mask, other=0.0)
    isnan = tl.math.isnan(x).to(x.dtype)
    s = tl.sigmoid(isnan)
    tl.store(out_ptr + off, s, mask=mask)


@triton.jit
def _sigmoid_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    x = tl.load(x_ptr + off, mask=mask, other=0.0)
    s = tl.sigmoid(x)
    tl.store(out_ptr + off, s, mask=mask)


@triton.jit
def _linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_off < M
    n_mask = n_off < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, K, BLOCK_K):
        k_off = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_off < K
        # x: [M, K] row-major
        a = tl.load(x_ptr + m_off[:, None] * K + k_off[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # w: [N, K] row-major; we need w[n, k] -> [BLOCK_N, BLOCK_K]
        w = tl.load(w_ptr + n_off[:, None] * K + k_off[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(w))

    if HAS_BIAS:
        bias = tl.load(b_ptr + n_off, mask=n_mask, other=0.0)
        acc = acc + bias[None, :]

    tl.store(out_ptr + m_off[:, None] * N + n_off[None, :], acc,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def forward(self, x):
        M = x.shape[0]
        dev = x.device
        dt = x.dtype

        # x = sigmoid(isnan(x))
        x0 = torch.empty((M, self.input_size), device=dev, dtype=dt)
        n0 = M * self.input_size
        _isnan_sigmoid_kernel[(triton.cdiv(n0, 256),)](
            x, x0, n0, BLOCK=256, num_warps=4)

        # h = fc1(x0)
        h = torch.empty((M, self.hidden_size), device=dev, dtype=dt)
        _linear_kernel[(triton.cdiv(M, 16), triton.cdiv(self.hidden_size, 16))](
            x0, self.fc1.weight, self.fc1.bias, h,
            M, self.hidden_size, self.input_size,
            HAS_BIAS=True, BLOCK_M=16, BLOCK_N=16, BLOCK_K=16, num_warps=4)

        # h = sigmoid(h)
        h2 = torch.empty((M, self.hidden_size), device=dev, dtype=dt)
        n2 = M * self.hidden_size
        _sigmoid_kernel[(triton.cdiv(n2, 256),)](
            h, h2, n2, BLOCK=256, num_warps=4)

        # out = fc2(h2)
        out = torch.empty((M, self.output_size), device=dev, dtype=dt)
        _linear_kernel[(triton.cdiv(M, 16), triton.cdiv(self.output_size, 16))](
            h2, self.fc2.weight, self.fc2.bias, out,
            M, self.output_size, self.hidden_size,
            HAS_BIAS=True, BLOCK_M=16, BLOCK_N=16, BLOCK_K=16, num_warps=4)

        return out
