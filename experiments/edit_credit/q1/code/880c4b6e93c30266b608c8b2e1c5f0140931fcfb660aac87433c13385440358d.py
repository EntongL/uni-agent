import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bf16_rne(f):
    u = f.to(tl.uint32, bitcast=True)
    lsb = (u >> 16) & 1
    u += 1536 + lsb
    u &= 0xFFFF0000
    return u.to(tl.float32, bitcast=True)


@triton.jit
def _fp32_rne(f):
    u = f.to(tl.uint32, bitcast=True)
    lsb = (u >> 23) & 1
    u += 127 + lsb
    u &= 0xFFFFFF00
    return u.to(tl.float32, bitcast=True)


@triton.jit
def _linear_kernel(
    a_ptr, b_ptr, c_ptr, bias_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    MODE: tl.constexpr,   # 0=bf16 (bf16-precision), 1=fp32 (fp32-acc)
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mm = offs_m[:, None] < M
    mn = offs_n[None, :] < N
    if MODE == 1:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            kc = offs_k[None, :] + _ * BLOCK_K
            a = tl.load(a_ptr + offs_m[:, None] * K + kc, mask=mm & (kc < K), other=0.0)
            b = tl.load(b_ptr + (offs_k[:, None] + _ * BLOCK_K) * N + offs_n[None, :],
                        mask=((offs_k[:, None] + _ * BLOCK_K) < K) & mn, other=0.0)
            acc += tl.dot(a, b, out_dtype=tl.float32)
        bias = tl.load(bias_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)
        acc = _fp32_rne(acc + bias[None, :])
        tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc, mask=mm & mn)
    else:
        bias = tl.load(bias_ptr + offs_n, mask=mn, other=0.0)
        biasb = _bf16_rne(bias.to(tl.float32))
        accb = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            kc = offs_k[None, :] + _ * BLOCK_K
            kmc = (offs_k[:, None] + _ * BLOCK_K) < K
            a = tl.load(a_ptr + offs_m[:, None] * K + kc, mask=mm & (kc < K), other=0.0)
            b = tl.load(b_ptr + (offs_k[:, None] + _ * BLOCK_K) * N + offs_n[None, :], mask=kmc & mn, other=0.0)
            part = tl.dot(a, b, out_dtype=a.dtype.element_ty).to(tl.float32)
            accb = _bf16_rne(accb + part)
        accb = _bf16_rne(accb + biasb[None, :])
        tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], accb.to(c_ptr.dtype.element_ty), mask=mm & mn)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        x = x.contiguous()
        w = w.contiguous()
        b = b.contiguous()
        M, K = x.shape
        N = self.out_features
        out = torch.empty((M, N), dtype=w.dtype, device=x.device)
        if x.dtype == torch.float32:
            mode, bm, bn, bk = 1, 32, 32, 32
        else:
            mode, bm, bn, bk = 0, 32, 32, 64
        grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
        _linear_kernel[grid](x, w, out, b, M, N, K,
                             BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, MODE=mode)
        return out
