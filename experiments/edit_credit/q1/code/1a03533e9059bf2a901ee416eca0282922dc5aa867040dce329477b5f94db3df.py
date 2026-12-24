import torch
import triton
import triton.language as tl


# SELU constants
_SCALE: tl.constexpr = 1.0507009873554804934193349852946
_ALPHA: tl.constexpr = 1.6732632423543772840177697317666
_LOG2E: tl.constexpr = 1.4426950408889634


@triton.jit
def _linear_kernel(
    X, W, B, OUT,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs_k
        k_mask = k < K
        a_ptrs = X + offs_m[:, None] * stride_xm + k[None, :] * stride_xk
        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b_ptrs = W + offs_n[None, :] * stride_wn + k[:, None] * stride_wk
        b = tl.load(b_ptrs, mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(a, b)

    bias = tl.load(B + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    out_ptrs = OUT + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _selu_threshold_kernel(
    X, OUT, N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    # exp(x) via exp2 for backend portability
    ex = tl.math.exp2(x * _LOG2E)
    # SELU: scale * x (x>0) else scale * (alpha * exp(x) - 1)
    pos = x > 0
    y = tl.where(pos, _SCALE * x, _SCALE * (_ALPHA * ex - 1.0))
    # Threshold(0.0, 0.0): out = x if x > 0 else 0
    y = tl.where(y > 0, y, 0.0)
    tl.store(OUT + offs, y.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        # Match reference parameter names/shapes for weight initialization.
        self.fc1 = torch.nn.Linear(input_size, hidden_size)
        self.fc2 = torch.nn.Linear(hidden_size, output_size)

    def forward(self, x):
        M, K = x.shape
        H = self.hidden_size
        N = self.output_size
        dev = x.device

        h = torch.empty((M, H), dtype=x.dtype, device=dev)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(H, BLOCK_N),)
        _linear_kernel[grid](
            x, self.fc1.weight, self.fc1.bias, h,
            M, H, K,
            x.stride(0), x.stride(1),
            self.fc1.weight.stride(0), self.fc1.weight.stride(1),
            h.stride(0), h.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )

        act = torch.empty((M, H), dtype=x.dtype, device=dev)
        total = M * H
        BLOCK = 256
        _selu_threshold_kernel[(triton.cdiv(total, BLOCK),)](
            h, act, total, BLOCK=BLOCK, num_warps=4,
        )

        out = torch.empty((M, N), dtype=x.dtype, device=dev)
        _linear_kernel[(triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)](
            act, self.fc2.weight, self.fc2.bias, out,
            M, N, H,
            act.stride(0), act.stride(1),
            self.fc2.weight.stride(0), self.fc2.weight.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out
