import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Each program computes one output row m (all N columns) as a
    # portable reduction over K (no tl.dot / tl.trans, which lower
    # unreliably on the Ascend backend).
    pid_m = tl.program_id(0)
    m = pid_m

    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_n = offs_n < N

    x_row = X_ptr + m * stride_xm
    w_ptrs = W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(x_row + offs_k * stride_xk).to(tl.float32)      # [BLOCK_K]
        b = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)  # [BLOCK_N, BLOCK_K]
        acc += tl.sum(a[None, :] * b, axis=1)
        w_ptrs += BLOCK_K * stride_wk

    bias = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    x = acc + bias

    # tanh in fp32
    e = tl.exp(-2.0 * x)
    tanh_x = 2.0 / (e + 1.0) - 1.0
    u = tanh_x
    # gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
    sh = 0.7071067811865476
    v2 = sh * sh * u * u
    e2 = tl.exp(-v2)
    erf_v = 1.0 - e2
    y = 0.5 * u * (1.0 + erf_v)

    out_ptrs = OUT_ptr + m * stride_om + offs_n * stride_on
    tl.store(out_ptrs, y.to(OUT_ptr.dtype.element_ty), mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight
        b = self.linear.bias
        M, K = x.shape
        N = w.shape[0]
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_N = 1024
        BLOCK_K = 64
        grid = (M,)
        _linear_tanh_gelu_kernel[grid](
            x, w, b, out,
            M, N, K,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
