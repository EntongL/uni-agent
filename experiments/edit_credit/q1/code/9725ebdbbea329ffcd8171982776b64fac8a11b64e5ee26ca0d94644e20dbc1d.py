import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_linear_bias_kernel(X, W, LB, BIAS, OUT,
                                M, N, K,
                                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """out[m, n] = (sigmoid(x[m, k]) @ W.T)[m, n] + lin_bias[n] + bias[n]

    W has shape (N, K). out[m,n] = sum_k sigmoid(x[m,k]) * W[n,k] + lb[n] + bias[n]
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = X + offs_m[:, None] * K
    w_ptrs = W + offs_n[None, :] * K

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.range(0, K, BK):
        k_offs = k + tl.arange(0, BK)
        xk = tl.load(x_ptrs + k_offs[None, :], mask=m_mask[:, None], other=0.0)
        wv = tl.load(w_ptrs + k_offs[:, None], mask=n_mask[None, :], other=0.0)
        s = tl.sigmoid(xk)
        acc += tl.dot(s.to(tl.float32), wv.to(tl.float32))

    lb = tl.load(LB + offs_n, mask=n_mask, other=0.0)
    bias = tl.load(BIAS + offs_n, mask=n_mask, other=0.0)
    acc = acc + lb[None, :] + bias[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.linear = nn.Linear(input_size, input_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.W = self.linear.weight
        self.lin_bias = self.linear.bias
        self.out_dtype = self.linear.weight.dtype

    def forward(self, x):
        M, K = x.shape
        N = self.input_size
        BM = 16 if M <= 16 else 32
        BN = 32 if N <= 32 else 64
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        out = torch.empty((M, N), device=x.device, dtype=self.out_dtype)
        _sigmoid_linear_bias_kernel[grid](
            x, self.W, self.lin_bias, self.bias, out,
            M, N, K, BM=BM, BN=BN, BK=BK,
        )
        return out
