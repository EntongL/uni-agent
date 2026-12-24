import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_floor_kernel(
    a_ptr, b_ptr, bias_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    a_ptrs = a_ptr + offs_m[:, None] * K + tl.arange(0, BK)[None, :]
    b_ptrs = b_ptr + tl.arange(0, BK)[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK * N

    bias = tl.load(bias_ptr + offs_n)
    result = tl.floor(acc + bias)
    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result)


def _run(a, b, bias, out):
    M, K = a.shape[1], a.shape[2]
    N = b.shape[2]
    BM = 64
    BN = 64
    BK = 32
    grid = (M // BM * (N // BN),)
    _baddbmm_floor_kernel[grid](
        a, b, bias, out, M, N, K,
        BM=BM, BN=BN, BK=BK,
    )


class ModelNew(nn.Module):
    def __init__(self, input_size, batch_size, bias_size):
        super().__init__()
        self.input_size = input_size
        self.batch_size = batch_size
        self.bias_size = bias_size
        self.tensor_a = nn.Parameter(torch.randn(batch_size, input_size, input_size))
        self.tensor_b = nn.Parameter(torch.randn(batch_size, input_size, input_size))
        self.bias = nn.Parameter(torch.randn(bias_size, input_size, 1))

    def forward(self, x):
        out = torch.empty((self.input_size, self.input_size),
                          device=self.tensor_a.device, dtype=torch.float32)
        _run(self.tensor_a, self.tensor_b, self.bias, out)
        return out
