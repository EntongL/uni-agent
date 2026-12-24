import torch
import triton
import triton.language as tl


# --- GEMM: out[M,N] = x[M,K] @ w[N,K]^T + b[N] ---
@triton.jit
def _gemm_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = w_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, b)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    bias = tl.load(b_ptr + offs_n).to(tl.float32)
    acc = acc + bias[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty),
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


# --- Fused SELU + Threshold(0.0, 0.0) = max(selu(x), 0) ---
@triton.jit
def _selu_threshold_kernel(
    x_ptr, out_ptr, n_elements,
    BLOCK: tl.constexpr,
):
    alpha: tl.constexpr = 1.0507009873554804934193349852946
    scale: tl.constexpr = 1.0507009873554804934193349852946
    gamma: tl.constexpr = 1.6732632423543772848170429916717

    pid = tl.program_id(0)
    start = pid * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < n_elements

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    selu = tl.where(x > 0, scale * x, alpha * tl.exp(x) - alpha)
    selu = selu * gamma
    y = tl.maximum(selu, 0.0)

    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def _run_gemm(x, w, b):
    M, K = x.shape
    N = w.shape[0]
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    BLOCK_M = 32
    BLOCK_N = 32
    BLOCK_K = 32
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
    _gemm_kernel[grid](
        x, w, b, out, M, N, K,
        x.stride(0), x.stride(1),
        w.stride(0), w.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        num_warps=4,
    )
    return out


def _run_selu_threshold(x):
    out = torch.empty_like(x)
    n_elements = x.numel()
    BLOCK = 256
    grid = (256,)
    _selu_threshold_kernel[grid](
        x, out, n_elements, BLOCK=BLOCK,
        num_warps=4,
    )
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.fc1 = torch.nn.Linear(input_size, hidden_size)
        self.fc2 = torch.nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = _run_gemm(x, self.fc1.weight, self.fc1.bias)
        x = _run_selu_threshold(x)
        x = _run_gemm(x, self.fc2.weight, self.fc2.bias)
        return x
