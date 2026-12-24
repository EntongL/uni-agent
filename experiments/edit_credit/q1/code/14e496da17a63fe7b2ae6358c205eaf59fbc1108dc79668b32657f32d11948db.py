import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   M, N, K,
                   stride_xm, stride_xk,
                   stride_wn, stride_wk,
                   stride_om, stride_on,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a_ptrs = x_ptr + (offs_m[:, None] * stride_xm) + (k0 + offs_k[None, :] * stride_xk)
        b_ptrs = w_ptr + (offs_n[None, :] * stride_wn) + (k0 + offs_k[:, None] * stride_wk)
        a = tl.load(a_ptrs, mask=mask_m[:, None] & (k0 + offs_k[None, :] < K), other=0.0).to(tl.float32)
        b = tl.load(b_ptrs, mask=mask_n[None, :] & (k0 + offs_k[:, None] < K), other=0.0).to(tl.float32)
        acc += tl.dot(a, b)

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    out_ptrs = out_ptr + (offs_m[:, None] * stride_om) + (offs_n[None, :] * stride_on)
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _sigmoid_kernel(x_ptr, out_ptr, N,
                    BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.sigmoid(x)
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _prod_kernel(x_ptr, out_ptr, N,
                 BLOCK: tl.constexpr):
    # one program per row
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=1.0).to(tl.float32)
    # prod(x) = exp(sum(log(x)))
    logx = tl.math.log(x)
    s = tl.sum(logx, axis=0)
    prod = tl.math.exp(s)
    tl.store(out_ptr + row, prod.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.w1 = nn.Parameter(torch.randn(hidden_size, input_size) * 0.02)
        self.b1 = nn.Parameter(torch.zeros(hidden_size))
        self.w2 = nn.Parameter(torch.randn(output_size, hidden_size) * 0.02)
        self.b2 = nn.Parameter(torch.zeros(output_size))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N1 = self.hidden_size
        N2 = self.output_size

        h1 = torch.empty(M, N1, device=x.device, dtype=torch.float32)
        h2 = torch.empty(M, N2, device=x.device, dtype=torch.float32)
        sig1 = torch.empty(M, N1, device=x.device, dtype=torch.float32)
        sig2 = torch.empty(M, N2, device=x.device, dtype=torch.float32)
        out = torch.empty(M, device=x.device, dtype=torch.float32)

        BM, BN, BK = 64, 64, 64
        grid1 = (triton.cdiv(M, BM) * triton.cdiv(N1, BN),)
        _linear_kernel[grid1](
            x, self.w1, self.b1, h1,
            M, N1, K,
            x.stride(0), x.stride(1),
            self.w1.stride(0), self.w1.stride(1),
            h1.stride(0), h1.stride(1),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )

        n = M * N1
        _sigmoid_kernel[(triton.cdiv(n, 256),)](h1, sig1, n, BLOCK=256)

        grid2 = (triton.cdiv(M, BM) * triton.cdiv(N2, BN),)
        _linear_kernel[grid2](
            sig1, self.w2, self.b2, h2,
            M, N2, N1,
            sig1.stride(0), sig1.stride(1),
            self.w2.stride(0), self.w2.stride(1),
            h2.stride(0), h2.stride(1),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )

        n2 = M * N2
        _sigmoid_kernel[(triton.cdiv(n2, 256),)](h2, sig2, n2, BLOCK=256)

        _prod_kernel[(M,)](sig2, out, N2, BLOCK=triton.next_power_of_2(N2))

        return out
