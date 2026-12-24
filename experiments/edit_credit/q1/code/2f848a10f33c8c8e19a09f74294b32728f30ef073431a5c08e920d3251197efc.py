import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_gemm_bias(
    x_ptr,          # (M, K) raw input, applied sigmoid elementwise
    w_ptr,          # (N, K) linear weight
    lb_ptr,         # (N,) linear bias
    eb_ptr,         # (N,) external bias
    out_ptr,        # (M, N) output
    M, N, K,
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

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for _ in tl.range(0, K, BLOCK_K):
        a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        a = tl.sigmoid(a)
        b_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]
        b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)

    lb = tl.load(lb_ptr + offs_n, mask=n_mask, other=0.0)
    eb = tl.load(eb_ptr + offs_n, mask=n_mask, other=0.0)
    acc = acc + (lb + eb)[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        # Replicate reference nn.Linear init so weight/bias match the reference.
        self.weight = nn.Parameter(torch.empty((input_size, input_size), dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty((input_size,), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in = input_size
        bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)
        # External bias matching reference self.bias (bias_shape)
        self.add_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.weight.shape[0]
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_M = min(16, triton.next_power_of_2(M))
        BLOCK_N = min(64, triton.next_power_of_2(N))
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _sigmoid_gemm_bias[grid](
            x, self.weight, self.bias, self.add_bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
