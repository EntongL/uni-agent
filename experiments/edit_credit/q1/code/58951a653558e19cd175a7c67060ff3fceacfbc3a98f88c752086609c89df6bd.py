import torch
import triton
import triton.language as tl


# SELU(x) = scale * (max(x,0) - min(x,0) + exp(min(x,0)) - 1)
# Threshold(0.0, 0.0): x > 0 ? x : 0.0  (relu)
_SCALE = tl.constexpr(1.0507009873554805)
_ALPHA = tl.constexpr(1.6732632423543772)


@triton.jit
def _fused_linear_selu_relu_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    M, N, K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_mask = (k0 + offs_k) < K
        a = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc += bias[None, :]

    selu = _SCALE * (tl.maximum(acc, 0.0) - tl.minimum(acc, 0.0)
                     + tl.exp(tl.minimum(acc, 0.0)) - 1.0)
    out = tl.maximum(selu, 0.0)

    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out.to(OUT_ptr.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _linear_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    M, N, K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_mask = (k0 + offs_k) < K
        a = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc += bias[None, :]

    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(OUT_ptr.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


def _run_matmul(X, W, B, fused, out_dtype):
    M, K = X.shape
    N = W.shape[0]
    out = torch.empty((M, N), device=X.device, dtype=out_dtype)

    BM = 16
    BN = max(16, triton.next_power_of_2(N))
    BK = max(16, min(triton.next_power_of_2(K), 32))

    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))

    if fused:
        _fused_linear_selu_relu_kernel[grid](
            X, W, B, out, M, N, K,
            BM=BM, BN=BN, BK=BK, num_warps=4)
    else:
        _linear_kernel[grid](
            X, W, B, out, M, N, K,
            BM=BM, BN=BN, BK=BK, num_warps=4)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.fc1 = torch.nn.Linear(input_size, hidden_size)
        self.fc2 = torch.nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h = _run_matmul(x, self.fc1.weight, self.fc1.bias, fused=True,
                        out_dtype=x.dtype)
        out = _run_matmul(h, self.fc2.weight, self.fc2.bias, fused=False,
                          out_dtype=x.dtype)
        return out
