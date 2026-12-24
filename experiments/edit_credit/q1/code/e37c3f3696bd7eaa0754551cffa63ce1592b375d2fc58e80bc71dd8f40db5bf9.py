import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   M, N, K,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # out[M, N] = x[M, K] @ w[N, K].T + b[N]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        # x: [M, K]
        x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        # w: [N, K]
        w = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]

    out = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _sigmoid_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.sigmoid(x.to(tl.float32)).to(x.dtype)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _sigmoid_prod_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # one program per row; out[M] = prod_i sigmoid(x[m,i])
    # computed as exp(sum(log(sigmoid(x)))) to avoid tl.prod
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + pid * N + offs, mask=mask, other=0.0)
    s = tl.sigmoid(x.to(tl.float32))
    log_sum = tl.sum(tl.log(s + 1e-30), axis=0)
    prod = tl.exp(log_sum)
    tl.store(out_ptr + pid, prod.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K1 = self.input_size
        N1 = self.hidden_size
        K2 = self.hidden_size
        N2 = self.output_size

        dev = x.device

        h1 = torch.empty((M, N1), device=dev, dtype=x.dtype)
        h2 = torch.empty((M, N2), device=dev, dtype=x.dtype)
        out = torch.empty((M,), device=dev, dtype=x.dtype)

        # fc1: h1 = x @ w1.T + b1
        BM, BN, BK = 64, 64, 32
        grid1 = (triton.cdiv(M, BM), triton.cdiv(N1, BN))
        _linear_kernel[grid1](
            x, self.fc1.weight, self.fc1.bias, h1,
            M, N1, K1,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )

        # sigmoid fc1 -> s1
        s1 = torch.empty((M, N1), device=dev, dtype=x.dtype)
        n_elem = M * N1
        _sigmoid_kernel[(triton.cdiv(n_elem, 256),)](h1, s1, n_elem, BLOCK=256)

        # fc2: h2 = s1 @ w2.T + b2
        grid2 = (triton.cdiv(M, BM), triton.cdiv(N2, BN))
        _linear_kernel[grid2](
            s1, self.fc2.weight, self.fc2.bias, h2,
            M, N2, K2,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )

        # prod(sigmoid(h2), dim=1)
        _sigmoid_prod_kernel[(M,)](h2, out, N2, BLOCK=max(N2, 1))

        return out
