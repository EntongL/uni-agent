import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_round_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    N, M, K,
    BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)

    n_mask = offs_n < N
    m_mask = offs_m < M

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=X_ptr.dtype.element_ty)

    for k in range(0, tl.cdiv(K, BLOCK_K)):
        offs_kk = k * BLOCK_K + offs_k
        k_mask = offs_kk < K

        x_ptrs = X_ptr + offs_m[:, None] * K + offs_kk[None, :]
        w_ptrs = W_ptr + offs_n[None, :] * K + offs_kk[:, None]

        x = tl.load(x_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0.0)
        w = tl.load(w_ptrs, mask=(n_mask[None, :] & k_mask[:, None]), other=0.0)

        acc += tl.dot(w, x)

    b_ptrs = B_ptr + offs_n
    b = tl.load(b_ptrs, mask=n_mask, other=0.0)
    acc += b[:, None]

    out = tl.round(acc)

    out_ptrs = OUT_ptr + offs_n[:, None] * M + offs_m[None, :]
    tl.store(out_ptrs, out, mask=(n_mask[:, None] & m_mask[None, :]))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        K = self.in_features
        N = self.out_features
        M = x.shape[0]
        x2d = x.reshape(M, K)
        W = self.linear.weight
        B = self.bias

        out = torch.empty((N, M), dtype=x2d.dtype, device=x2d.device)

        # pad dims to at least 16 for tl.dot
        BLOCK_N = max(16, triton.next_power_of_2(N))
        BLOCK_M = max(16, triton.next_power_of_2(M))
        BLOCK_K = max(16, triton.next_power_of_2(K))

        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(M, BLOCK_M))
        _linear_round_kernel[grid](x2d, W, B, out, N, M, K,
                                   BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)

        out = out.t().contiguous()
        return out.reshape(*x.shape[:-1], N)


def get_inputs():
    batch_size = 16
    in_features = 8
    return [torch.randn(batch_size, in_features)]


def get_init_inputs():
    in_features = 8
    out_features = 4
    bias_shape = (out_features,)
    return [in_features, out_features, bias_shape]
