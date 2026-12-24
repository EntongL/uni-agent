import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_bias_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    M, N, K,
    sxm, sxk,
    swn, swk,
    som, son,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    a_ptrs = X_ptr + offs_m[:, None] * sxm + offs_k[None, :] * sxk
    b_ptrs = W_ptr + offs_n[None, :] * swn + offs_k[:, None] * swk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * sxk
        b_ptrs += BLOCK_K * swk

    bias = tl.load(B_ptr + offs_n, mask=n_mask, other=0.0)
    acc = acc + bias[None, :]

    out_ptrs = OUT_ptr + offs_m[:, None] * som + offs_n[None, :] * son
    tl.store(out_ptrs, acc.to(OUT_ptr.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _act_kernel(
    X_ptr, OUT_ptr,
    total,
    BLOCK: tl.constexpr,
):
    base = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    for start in range(base, total, step):
        n = start + tl.arange(0, BLOCK)
        mask = n < total
        x = tl.load(X_ptr + n, mask=mask, other=0.0).to(tl.float32)
        ax = tl.abs(x)
        e = tl.exp(-2.0 * ax)
        th = (1.0 - e) / (1.0 + e)
        tan = th / tl.sqrt(1.0 - th * th)
        tan = tl.maximum(tan, -0.5)
        tan = tl.minimum(tan, 0.5)
        tl.store(OUT_ptr + n, tan.to(OUT_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, input_size)

    def _linear(self, x, lin):
        M, K = x.shape
        N = lin.out_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM, BN, BK = 16, 16, 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _matmul_bias_kernel[grid](
            x, lin.weight, lin.bias, out,
            M, N, K,
            x.stride(0), x.stride(1),
            lin.weight.stride(0), lin.weight.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
            num_warps=4,
        )
        return out

    def forward(self, x):
        x = x.contiguous()
        h1 = self._linear(x, self.fc1)

        total = h1.numel()
        h2 = torch.empty_like(h1)
        BLOCK = 1024
        _act_kernel[(256,)](h1, h2, total, BLOCK=BLOCK)

        out = self._linear(h2, self.fc2)
        return out
