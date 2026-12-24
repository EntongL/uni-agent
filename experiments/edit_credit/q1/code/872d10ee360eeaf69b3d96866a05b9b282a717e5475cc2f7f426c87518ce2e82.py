import torch
import triton
import triton.language as tl


# ---- fused: linear + SELU + Threshold(0.0, 0.0) ----
# SELU(x) = scale * (max(x,0) - min(x,0) + exp(min(x,0)) - 1)
# Threshold(0.0, 0.0): x > 0 ? x : 0.0  (relu)
_SCALE = tl.constexpr(1.0507009873554805)
_ALPHA = tl.constexpr(1.6732632423543772)


@triton.jit
def _fused_linear_selu_relu_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    M, K,
    N: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return

    offs_n = tl.arange(0, N)
    n_mask = offs_n < N
    offs_k = tl.arange(0, BK)

    bias = tl.load(B_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)

    for n in range(N):
        acc = bias[n]
        w_base = W_ptr + n * K
        for k0 in range(0, K, BK):
            k_mask = (k0 + offs_k) < K
            xk = tl.load(X_ptr + row * K + k0 + offs_k,
                         mask=k_mask, other=0.0).to(tl.float32)
            wk = tl.load(w_base + k0 + offs_k,
                         mask=k_mask, other=0.0).to(tl.float32)
            acc += tl.sum(xk * wk)
        # SELU
        selu = _SCALE * (tl.maximum(acc, 0.0) - tl.minimum(acc, 0.0)
                         + tl.exp(tl.minimum(acc, 0.0)) - 1.0)
        # Threshold(0.0, 0.0) == relu
        out = tl.maximum(selu, 0.0)
        tl.store(OUT_ptr + row * N + n, out.to(OUT_ptr.dtype.element_ty))


# ---- plain linear (fc2) ----
@triton.jit
def _linear_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    M, K,
    N: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return

    offs_n = tl.arange(0, N)
    n_mask = offs_n < N
    offs_k = tl.arange(0, BK)

    bias = tl.load(B_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)

    for n in range(N):
        acc = bias[n]
        w_base = W_ptr + n * K
        for k0 in range(0, K, BK):
            k_mask = (k0 + offs_k) < K
            xk = tl.load(X_ptr + row * K + k0 + offs_k,
                         mask=k_mask, other=0.0).to(tl.float32)
            wk = tl.load(w_base + k0 + offs_k,
                         mask=k_mask, other=0.0).to(tl.float32)
            acc += tl.sum(xk * wk)
        tl.store(OUT_ptr + row * N + n, acc.to(OUT_ptr.dtype.element_ty))


def _run_matmul(X, W, B, fused, out_dtype):
    M, K = X.shape
    N = W.shape[0]
    out = torch.empty((M, N), device=X.device, dtype=out_dtype)
    BK = 32

    if fused:
        _fused_linear_selu_relu_kernel[(M,)](
            X, W, B, out, M, K, N=N, BK=BK, num_warps=4)
    else:
        _linear_kernel[(M,)](
            X, W, B, out, M, K, N=N, BK=BK, num_warps=4)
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
