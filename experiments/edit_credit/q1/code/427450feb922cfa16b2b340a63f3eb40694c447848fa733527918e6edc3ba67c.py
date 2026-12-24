import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_bias_kernel(A_ptr, W_ptr, B_ptr, C_ptr, M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(A_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(W_ptr + offs_n[:, None] * K + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))
    bias = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc += bias[None, :]
    c = acc.to(C_ptr.dtype.element_ty)
    tl.store(C_ptr + offs_m[:, None] * N + offs_n[None, :], c,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _relu_softmax_hardtanh_kernel(x_ptr, out_ptr, M, H, BLOCK_SIZE: tl.constexpr):
    nprog = tl.num_programs(0)
    for row in range(0, M, nprog):
        base = x_ptr + row * H
        out_base = out_ptr + row * H

        m = tl.full((), float("-inf"), tl.float32)
        for off in range(0, H, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < H
            xv = tl.load(base + cols, mask=mask, other=float("-inf")).to(tl.float32)
            xv = tl.maximum(xv, 0.0)
            m = tl.maximum(m, tl.max(xv, 0))

        denom = 0.0
        for off in range(0, H, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < H
            xv = tl.load(base + cols, mask=mask, other=float("-inf")).to(tl.float32)
            xv = tl.maximum(xv, 0.0)
            e = tl.exp(xv - m)
            denom += tl.sum(e, 0)

        for off in range(0, H, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < H
            xv = tl.load(base + cols, mask=mask, other=float("-inf")).to(tl.float32)
            xv = tl.maximum(xv, 0.0)
            e = tl.exp(xv - m) / denom
            e = tl.minimum(tl.maximum(e, -1.0), 1.0)
            tl.store(out_base + cols, e.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        W1 = self.fc1.weight
        B1 = self.fc1.bias
        W2 = self.fc2.weight
        B2 = self.fc2.bias

        h1 = torch.empty((M, self.hidden_size), dtype=x.dtype, device=x.device)
        grid1 = (triton.cdiv(M, 16), triton.cdiv(self.hidden_size, 16))
        _matmul_bias_kernel[grid1](x, W1, B1, h1, M, self.hidden_size, self.input_size,
                                   BM=16, BN=16, BK=32)

        sm = torch.empty_like(h1)
        _relu_softmax_hardtanh_kernel[(1,)](h1, sm, M, self.hidden_size, BLOCK_SIZE=128)

        h2 = torch.empty((M, self.num_classes), dtype=x.dtype, device=x.device)
        grid2 = (triton.cdiv(M, 16), triton.cdiv(self.num_classes, 16))
        _matmul_bias_kernel[grid2](sm, W2, B2, h2, M, self.num_classes, self.hidden_size,
                                   BM=16, BN=16, BK=32)
        return h2
