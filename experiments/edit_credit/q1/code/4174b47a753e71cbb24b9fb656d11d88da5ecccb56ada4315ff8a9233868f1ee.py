import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmat_gemm_kernel(
    x_ptr, W_ptr, b_ptr, bias_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        x_tile = tl.load(x_ptrs)
        w_tile = tl.load(w_ptrs)
        x_sig = tl.sigmoid(x_tile)
        acc += tl.dot(x_sig, w_tile)
        x_ptrs += BK
        w_ptrs += BK

    b_tile = tl.load(b_ptr + offs_n)
    bias_tile = tl.load(bias_ptr + offs_n)
    out = acc + b_tile[None, :] + bias_tile[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.linear = nn.Linear(input_size, input_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M, K = x.shape
        N = self.input_size
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        BM = 16
        BN = 16
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _sigmat_gemm_kernel[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
