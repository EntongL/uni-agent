import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # OUT[M, N] = X[M, K] @ W[N, K]^T + B[N]  (fp16, fp32 accumulation)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        x = tl.load(x_ptrs)
        w = tl.load(w_ptrs)
        acc = tl.dot(x, w, acc)
        x_ptrs += BK
        w_ptrs += BK

    b = tl.load(B_ptr + offs_n).to(tl.float32)
    acc = acc + b[None, :]

    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(OUT_ptr.dtype.element_ty))


@triton.jit
def _relu_kernel(X_ptr, OUT_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(X_ptr + offs, mask=mask)
    y = tl.maximum(x, 0.0)
    tl.store(OUT_ptr + offs, y, mask=mask)


@triton.jit
def _softmax_hardtanh_kernel(X_ptr, OUT_ptr, N, BLOCK: tl.constexpr):
    # one program per row; N is a compile-time power-of-two row length
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(X_ptr + row * N + offs)
    xf = x.to(tl.float32)
    m = tl.max(xf, 0)
    e = tl.exp(xf - m)
    s = tl.sum(e, 0)
    y = e / s
    y = tl.minimum(tl.maximum(y, -1.0), 1.0)
    tl.store(OUT_ptr + row * N + offs, y.to(OUT_ptr.dtype.element_ty))


@triton.jit
def _finalize_kernel(X_ptr, W_ptr, B_ptr, OUT_ptr,
                     M, N: tl.constexpr, K: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # OUT[M, N] = X[M, K] @ W[N, K]^T + B[N]; manual accumulation, no tl.dot
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    nmask = offs_n < N
    offs_k = tl.arange(0, BK)

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        x = tl.load(x_ptrs).to(tl.float32)
        w = tl.load(w_ptrs, mask=nmask[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(x[:, :, None] * w[None, :, :], axis=1)
        x_ptrs += BK
        w_ptrs += BK

    b = tl.load(B_ptr + offs_n, mask=nmask, other=0.0).to(tl.float32)
    acc += b[None, :]

    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(OUT_ptr.dtype.element_ty),
             mask=(offs_m[:, None] < M) & nmask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def forward(self, x):
        dev = x.device
        M, K1 = x.shape
        N1 = self.hidden_size
        K2 = self.hidden_size
        N2 = self.num_classes

        x2d = x.reshape(M, K1).contiguous()
        w1 = self.fc1.weight  # [N1, K1]
        b1 = self.fc1.bias    # [N1]
        w2 = self.fc2.weight  # [N2, K2]
        b2 = self.fc2.bias    # [N2]

        # fp16 operands so numerics match the CANN fp16 reference
        x16 = x2d.to(torch.float16).contiguous()
        w1 = w1.to(torch.float16).contiguous()
        b1 = b1.to(torch.float16).contiguous()
        w2 = w2.to(torch.float16).contiguous()
        b2 = b2.to(torch.float16).contiguous()

        h1 = torch.empty((M, N1), device=dev, dtype=torch.float16)
        BM, BN, BK = 16, 64, 64
        _matmul_kernel[(M // BM, N1 // BN)](
            x16, w1, b1, h1, M, N1, K1, BM=BM, BN=BN, BK=BK,
        )

        h1r = torch.empty((M, N1), device=dev, dtype=torch.float16)
        n_elements = M * N1
        RB = 1024
        _relu_kernel[(triton.cdiv(n_elements, RB),)](h1, h1r, n_elements, BLOCK=RB)

        h1s = torch.empty((M, N1), device=dev, dtype=torch.float16)
        _softmax_hardtanh_kernel[(M,)](h1r, h1s, N1, BLOCK=N1)

        out = torch.empty((M, N2), device=dev, dtype=torch.float16)
        BM, BN, BK = 16, 16, 64
        _finalize_kernel[(triton.cdiv(M, BM),)](
            h1s, w2, b2, out, M, N2, K2, BM=BM, BN=BN, BK=BK,
        )

        return out
