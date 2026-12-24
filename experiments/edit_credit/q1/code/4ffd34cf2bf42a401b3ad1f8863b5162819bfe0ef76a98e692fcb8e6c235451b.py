import torch
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                    M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = x_ptr + (offs_m[:, None] * K) + offs_k[None, :]
    # weight is [N, K] (out_features, in_features)
    w_ptrs = w_ptr + (offs_n[:, None] * K) + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
        acc += tl.dot(x, tl.trans(w))
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _relu_bmm_kernel(x_ptr, out_ptr, M,
                     BM: tl.constexpr):
    # x is [M, 1] (the linear2 output, already squeezed to [M])
    # out is [M, 1, 1] = bmm(x.unsqueeze(2), x.unsqueeze(2).transpose(1,2))
    # result[m,0,0] = relu(x[m]) * relu(x[m])
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    m_mask = offs_m < M
    x = tl.load(x_ptr + offs_m, mask=m_mask, other=0.0)
    x = tl.maximum(x, 0.0)
    result = x * x
    out_ptrs = out_ptr + offs_m
    tl.store(out_ptrs, result, mask=m_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.linear1 = torch.nn.Linear(10, 5)
        self.linear2 = torch.nn.Linear(5, 1)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]

        h1 = torch.empty((M, 5), device=x.device, dtype=torch.float32)
        grid1 = (triton.cdiv(M, 32) * triton.cdiv(5, 32),)
        _linear_kernel[grid1](
            x, self.linear1.weight, self.linear1.bias, h1,
            M, 5, 10, BM=32, BN=32, BK=10,
        )

        h2 = torch.empty((M, 1), device=x.device, dtype=torch.float32)
        grid2 = (triton.cdiv(M, 32) * triton.cdiv(1, 32),)
        _linear_kernel[grid2](
            h1, self.linear2.weight, self.linear2.bias, h2,
            M, 1, 5, BM=32, BN=32, BK=5,
        )

        out = torch.empty((M, 1, 1), device=x.device, dtype=torch.float32)
        grid3 = (triton.cdiv(M, 32),)
        _relu_bmm_kernel[grid3](
            h2, out, M, BM=32,
        )
        return out
