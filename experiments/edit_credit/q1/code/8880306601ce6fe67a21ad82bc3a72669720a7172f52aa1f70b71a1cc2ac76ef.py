import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------

@triton.jit
def _round_tf32(x):
    """Round a fp32 value to a TF32 (10-bit-mantissa) value, kept in fp32."""
    return (x.to(tl.int32, bitcast=True) & -8192).to(tl.float32, bitcast=True)


@triton.jit
def _linear_relu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                        M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """out[m, n] = relu(x @ W^T + b). x:(M,K), W:(N,K), b:(N,), out:(M,N)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BK)):
        kmask = offs_k < K
        a = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & kmask[None, :], other=0.0)
        b = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None],
                    mask=mask_n[None, :] & kmask[:, None], other=0.0)
        acc = tl.dot(_round_tf32(a), _round_tf32(b), acc)
        offs_k += BK

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]
    acc = tl.maximum(acc, 0.0)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, N,
                    BLOCK: tl.constexpr):
    """Row-wise softmax along axis 1. x/out: (M, N) row-major, float32."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N

    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    y = e / s
    y = tl.where(mask, y, 0.0)
    tl.store(out_ptr + row * N + offs, y)


@triton.jit
def _hardtanh_kernel(x_ptr, out_ptr, numel,
                     BLOCK: tl.constexpr):
    """out = clamp(x, -1, 1) over the flattened tensor."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.minimum(tl.maximum(x, -1.0), 1.0)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """out[m, n] = x @ W^T + b. x:(M,K), W:(N,K), b:(N,), out:(M,N)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BK)):
        kmask = offs_k < K
        a = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & kmask[None, :], other=0.0)
        b = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None],
                    mask=mask_n[None, :] & kmask[:, None], other=0.0)
        acc = tl.dot(_round_tf32(a), _round_tf32(b), acc)
        offs_k += BK

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def forward(self, x):
        M, K = x.shape
        H = self.hidden_size
        C = self.num_classes

        x = x.contiguous()

        # fc1 + relu
        h = torch.empty((M, H), device=x.device, dtype=x.dtype)
        _linear_relu_kernel[(triton.cdiv(M, 16), triton.cdiv(H, 64))](
            x, self.fc1.weight, self.fc1.bias, h, M, H, K,
            BM=16, BN=64, BK=64)

        # softmax over dim 1
        s = torch.empty((M, H), device=x.device, dtype=x.dtype)
        _softmax_kernel[(M,)](h, s, H, BLOCK=triton.next_power_of_2(H))

        # hardtanh
        ht = torch.empty((M, H), device=x.device, dtype=x.dtype)
        numel = M * H
        _hardtanh_kernel[(triton.cdiv(numel, 1024),)](s, ht, numel, BLOCK=1024)

        # fc2
        out = torch.empty((M, C), device=x.device, dtype=x.dtype)
        _linear_kernel[(triton.cdiv(M, 16), triton.cdiv(C, 16))](
            ht, self.fc2.weight, self.fc2.bias, out, M, C, H,
            BM=16, BN=16, BK=64)

        return out
