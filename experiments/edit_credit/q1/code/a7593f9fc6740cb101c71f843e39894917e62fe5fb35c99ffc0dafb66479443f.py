import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_round_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    N, M,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, K)

    n_mask = offs_n < N
    m_mask = offs_m < M

    # x tile: (BLOCK_M, K)  values x[m, k]
    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
    # w tile: (BLOCK_N, K)  values W[n, k]
    w_ptrs = W_ptr + offs_n[:, None] * K + offs_k[None, :]
    w = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)

    # acc[n, m] = sum_k W[n,k] * x[m,k]
    xt = tl.trans(x)                       # (K, M)
    prod = w[:, :, None] * xt[None, :, :]  # (N, K, M)
    acc = tl.sum(prod, axis=1)             # (N, M)

    b_ptrs = B_ptr + offs_n
    b = tl.load(b_ptrs, mask=n_mask, other=0.0)
    acc += b[:, None]

    # torch.round == round-half-to-even (banker's rounding)
    fl = tl.floor(acc)
    frac = acc - fl
    up = fl + 1.0
    fl_even = ((fl.to(tl.int32) & 1) == 0)
    out = tl.where(frac > 0.5, up, tl.where(frac < 0.5, fl, tl.where(fl_even, fl, up)))
    out = out.to(acc.dtype)

    # store directly into final (M, N) layout: OUT[m, n]
    outT = tl.trans(out)                   # (M, N)
    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, outT, mask=(m_mask[:, None] & n_mask[None, :]))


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

        out = torch.empty((M, N), dtype=x2d.dtype, device=x2d.device)

        K_cp = triton.next_power_of_2(K)
        BLOCK_N = max(1, triton.next_power_of_2(N))
        BLOCK_M = max(1, triton.next_power_of_2(M))

        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(M, BLOCK_M))
        _linear_round_kernel[grid](x2d, W, B, out, N, M,
                                   K=K_cp, BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)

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
