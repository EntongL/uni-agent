import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_kernel(
    X, W, Bias, Out,
    N, M,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, M, BK):
        offs_k = k + tl.arange(0, BK)
        x = tl.load(X + offs_m[:, None] * M + offs_k[None, :],
                    mask=m_mask[:, None], other=0.0)
        w = tl.load(W + offs_n[:, None] * M + offs_k[None, :],
                    mask=(offs_n < N)[:, None], other=0.0)
        acc += tl.dot(x, tl.trans(w))
    bias = tl.load(Bias + offs_n, mask=offs_n < N, other=0.0)
    result = acc + bias[None, :]
    result = tl.math.tanh(result)
    out_ptr = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr, result.to(Out.dtype.element_ty),
             mask=m_mask[:, None] & (offs_n < N)[None, :])


@triton.jit
def _sort_kernel(
    In, Out,
    M, N,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    vals = tl.load(In + row * N + tl.arange(0, N))
    sorted_vals = tl.sort(vals)
    tl.store(Out + row * N + tl.arange(0, N), sorted_vals)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        w = torch.randn(out_features, in_features) * (in_features ** -0.5)
        b = torch.zeros(out_features)
        self.register_buffer("weight", w)
        self.register_buffer("bias", b)

    def forward(self, x):
        x = x.contiguous()
        M = self.in_features
        N = self.out_features
        linear_out = torch.empty((x.shape[0], N), dtype=x.dtype, device=x.device)
        BM, BN, BK = 64, 64, 32
        grid = ((x.shape[0] // BM) * (N // BN),)
        _linear_tanh_kernel[grid](
            x, self.weight, self.bias, linear_out,
            N, M,
            BM=BM, BN=BN, BK=BK,
        )
        result = torch.empty_like(linear_out)
        _sort_kernel[(x.shape[0],)](linear_out, result, M, N, BLOCK=N)
        return result
