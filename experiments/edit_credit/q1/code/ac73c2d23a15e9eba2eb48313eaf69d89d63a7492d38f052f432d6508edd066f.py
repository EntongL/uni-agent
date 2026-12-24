import torch
import triton
import triton.language as tl


@triton.jit
def _gemm_relu_kernel(
    A, B, Bias, C,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B + (offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_n[None, :] < N) & (offs_k[:, None] < K), other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    bias = tl.load(Bias + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    # SELU
    alpha = 1.6732632423543772
    scale = 1.0507009873554805
    acc = tl.where(acc > 0, scale * acc, alpha * (tl.exp(acc) - 1))

    # Threshold(0.0, 0.0) -> relu
    acc = tl.maximum(acc, 0.0)

    c_ptrs = C + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
    tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@triton.jit
def _gemm_kernel(
    A, B, Bias, C,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B + (offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_n[None, :] < N) & (offs_k[:, None] < K), other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    bias = tl.load(Bias + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    c_ptrs = C + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
    tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Buffers are moved to the device by model.npu(device=...) and hold the
        # same values as the reference module's Linear weights/biases.
        self.register_buffer("w1", torch.empty(hidden_size, input_size))
        self.register_buffer("b1", torch.empty(hidden_size))
        self.register_buffer("w2", torch.empty(output_size, hidden_size))
        self.register_buffer("b2", torch.empty(output_size))

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K1 = self.input_size
        N1 = self.hidden_size
        K2 = self.hidden_size
        N2 = self.output_size

        w1 = self.w1
        b1 = self.b1
        w2 = self.w2
        b2 = self.b2

        h = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BM1 = 16
        BN1 = triton.next_power_of_2(N1)
        BK1 = triton.next_power_of_2(K1)
        grid1 = (triton.cdiv(M, BM1), triton.cdiv(N1, BN1))
        _gemm_relu_kernel[grid1](
            x, w1, b1, h,
            M, N1, K1,
            x.stride(0), x.stride(1),
            w1.stride(0), w1.stride(1),
            h.stride(0), h.stride(1),
            BLOCK_M=BM1, BLOCK_N=BN1, BLOCK_K=BK1,
        )

        BM2 = 16
        BN2 = triton.next_power_of_2(N2)
        BK2 = triton.next_power_of_2(K2)
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _gemm_kernel[grid2](
            h, w2, b2, out,
            M, N2, K2,
            h.stride(0), h.stride(1),
            w2.stride(0), w2.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=BM2, BLOCK_N=BN2, BLOCK_K=BK2,
        )

        return out
