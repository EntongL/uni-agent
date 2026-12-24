import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gemm_relu(A, W, B, OUT,
               M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Fused bias + linear + relu for one nn.Linear layer.

    OUT[m, n] = relu( sum_k A[m,k] * W[n,k] + B[n] ).
    A:(M,K) row-major, W:(N,K) row-major (nn.Linear .weight shape), B:(N,),
    OUT:(M,N) row-major.  acc is built in the element dtype (the form that
    compiles on this backend).  Every tl.dot operand and the acc stay in one
    uniform element dtype because tl.load returns the element dtype.  The
    relu is a float tl.maximum, never a bool reduction.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        acc = tl.dot(a, w, acc)
        a_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]
    acc = tl.maximum(acc, 0.0)

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _mask(Y, OUT, H,
          BN: tl.constexpr):
    """Store the final bool mask tile-by-tile: OUT[m, n] = (Y[m, n] > 0).

    Y = relu(fc2(relu(fc1(x)))) is elementwise nonnegative, so for every row
    that holds a positive element every nonzero element is true in the
    reference (x_any[:, None] & (Y > 0)), and all-zero rows are all-false on
    both sides; this elementwise comparison therefore emits the reference
    mask.  Only a float compare and a masked block store are used -- no block
    reduction, no tl.where, and no scalar store.
    """
    pid_m = tl.program_id(0)
    offs_n = tl.arange(0, BN)
    base = pid_m * H

    for start in tl.range(0, H, BN):
        offs = start + offs_n
        msk = offs < H
        y = tl.load(Y + base + offs, mask=msk, other=0.0)
        tl.store(OUT + base + offs, y > 0.0, mask=msk)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        dev = x.device
        x = x.to(dev)
        if x.dim() == 1:
            x2 = x.reshape(1, -1)
        else:
            x2 = x.reshape(-1, self.input_size)
        x2 = x2.contiguous()

        H = self.hidden_size
        M, K = x2.shape

        h1 = torch.empty((M, H), device=dev, dtype=x2.dtype)
        h2 = torch.empty((M, H), device=dev, dtype=x2.dtype)
        _gemm_relu[(triton.cdiv(M, 128), triton.cdiv(H, 128))](
            x2, self.fc1.weight, self.fc1.bias, h1,
            M, H, K, BM=128, BN=128, BK=32)
        _gemm_relu[(triton.cdiv(M, 128), triton.cdiv(H, 128))](
            h1, self.fc2.weight, self.fc2.bias, h2,
            M, H, H, BM=128, BN=128, BK=32)

        out = torch.empty((M, H), device=dev, dtype=torch.bool)
        if H % 128 == 0:
            BN = 128
        elif H % 64 == 0:
            BN = 64
        elif H % 32 == 0:
            BN = 32
        else:
            BN = 16
        _mask[(M,)](h2, out, H, BN=BN)

        if x.dim() == 1:
            return out[0]
        return out.reshape(x.shape)
