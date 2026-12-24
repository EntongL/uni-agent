import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_linear_kernel(hs_ptr, w_ptr, out_ptr,
                             M, N, K,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                             BLOCK_K: tl.constexpr, OUT_DTYPE: tl.constexpr):
    # hs : (M, K)  = Hardswish(tanh(x))  computed in float32 on host
    # w  : (N, K)  = nn.Linear weight
    # out[m, n] = sum_k hs[m, k] * w[n, k]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    hs_ptrs = hs_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W is (N, K); load tile w[n, k] = W[n, k] -> shape [BLOCK_N, BLOCK_K]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(hs_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
        acc += tl.dot(a, tl.trans(b))
        hs_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(OUT_DTYPE), mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        w = self.linear.weight
        K = self.linear.in_features
        N = self.linear.out_features

        # Match nn.Tanh numerics: compute tanh in float32 then round to x dtype.
        x2d = x.reshape(-1, K)
        th = torch.tanh(x2d.float()).to(x2d.dtype)
        # Hardswish(beta=0.5): h * relu6(h + 3) / 12
        hs = (th * torch.clamp(th + 3.0, 0.0, 6.0) / 12.0).contiguous()
        M = hs.shape[0]

        out = torch.empty((M, N), dtype=x2d.dtype, device=x2d.device)

        BLOCK_M = min(triton.next_power_of_2(M), 128)
        BLOCK_N = min(triton.next_power_of_2(N), 128)
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _hardswish_linear_kernel[grid](
            hs, w, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            OUT_DTYPE=x2d.dtype,
            num_warps=4,
        )
        return out.reshape(x.shape)
