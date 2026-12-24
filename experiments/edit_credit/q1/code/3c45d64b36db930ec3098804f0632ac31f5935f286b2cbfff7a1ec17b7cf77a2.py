import torch
import torch.nn as nn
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
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        x = tl.load(x_ptr + (offs_m[:, None] * K) + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # w is [N, K]
        w = tl.load(w_ptr + (offs_n[None, :] * K) + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(x, w)

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]
    tl.store(out_ptr + (offs_m[:, None] * N) + offs_n[None, :], acc,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _softplus_div_kernel(x_ptr, out_ptr, N,
                         BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask = (offs_m[:, None] < 64) & (offs_n[None, :] < N)
    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    # softplus: log(1 + exp(x)), numerically stable
    sp = tl.log(1.0 + tl.exp(x))
    out = sp * 0.5
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        h1 = torch.empty((M, self.hidden_size), device=x.device, dtype=torch.float32)
        h2 = torch.empty((M, self.hidden_size), device=x.device, dtype=torch.float32)
        out = torch.empty((M, self.output_size), device=x.device, dtype=torch.float32)

        w1 = self.fc1.weight  # [hidden, input]
        b1 = self.fc1.bias    # [hidden]
        w2 = self.fc2.weight  # [output, hidden]
        b2 = self.fc2.bias    # [output]

        BM, BN, BK = 64, 64, 64
        grid1 = (triton.cdiv(M, BM) * triton.cdiv(self.hidden_size, BN),)
        _linear_kernel[grid1](x, w1, b1, h1, M, self.hidden_size, self.input_size,
                              BM=BM, BN=BN, BK=BK)

        grid_sp = (triton.cdiv(M, BM) * triton.cdiv(self.hidden_size, BN),)
        _softplus_div_kernel[grid_sp](h1, h2, self.hidden_size, BM=BM, BN=BN)

        grid2 = (triton.cdiv(M, BM) * triton.cdiv(self.output_size, BN),)
        _linear_kernel[grid2](h2, w2, b2, out, M, self.output_size, self.hidden_size,
                              BM=BM, BN=BN, BK=BK)
        return out
