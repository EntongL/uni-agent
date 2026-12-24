import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_blk_k(x_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = BLOCK_M * pid + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    rmask = offs_m < M
    cmask = offs_n < N
    v = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=rmask[:, None] & cmask[None, :], other=0.0)
    v = tl.maximum(v, 0.0)
    tl.store(x_ptr + offs_m[:, None] * N + offs_n[None, :], v,
             mask=rmask[:, None] & cmask[None, :])


@triton.jit
def _soft_blk_k(x_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = BLOCK_M * pid + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    rmask = offs_m < M
    cmask = offs_n < N
    v = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=rmask[:, None] & cmask[None, :], other=0.0)
    mx = tl.max(v, 1)
    e = tl.exp(v - mx[:, None])
    e = e / tl.sum(e, 1)[:, None]
    tl.store(x_ptr + offs_m[:, None] * N + offs_n[None, :], e,
             mask=rmask[:, None] & cmask[None, :])


@triton.jit
def _ht_blk_k(x_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = BLOCK_M * pid + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    rmask = offs_m < M
    cmask = offs_n < N
    v = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=rmask[:, None] & cmask[None, :], other=0.0)
    v = tl.minimum(tl.maximum(v, -1.0), 1.0)
    tl.store(x_ptr + offs_m[:, None] * N + offs_n[None, :], v,
             mask=rmask[:, None] & cmask[None, :])


@triton.jit
def _mm_blk_k(a_ptr, w_ptr, b_ptr, o_ptr, M, K, C,
              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    nbn = tl.cdiv(C, BLOCK_N)
    pm = pid // nbn
    pn = pid % nbn
    offs_m = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    msk = offs_m < M
    nsk = offs_n < C
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        aa = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :],
                     mask=msk[:, None], other=0.0)
        bb = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None],
                     mask=nsk[None, :], other=0.0)
        acc = tl.dot(aa, bb) + acc
    bbias = tl.load(b_ptr + offs_n, mask=nsk, other=0.0)
    acc = acc + bbias[None, :]
    tl.store(o_ptr + offs_m[:, None] * C + offs_n[None, :], acc,
             mask=msk[:, None] & nsk[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_sz, hid_sz, num_cls):
        super().__init__()
        self.fc1 = nn.Linear(in_sz, hid_sz)
        self.fc2 = nn.Linear(hid_sz, num_cls)

    def forward(self, x):
        M, K = x.shape
        N = self.fc1.out_features
        C = self.fc2.out_features
        h1 = torch.empty(M, N, device=x.device, dtype=torch.float32)
        out = torch.empty(M, C, device=x.device, dtype=torch.float32)
        grid1 = (M * N,)
        _mm_blk_k[grid1](x, self.fc1.weight, self.fc1.bias, h1, M, K, N,
                         BLOCK_M=16, BLOCK_N=16, BLOCK_K=64)
        grid_r = (triton.cdiv(M, 16),)
        _relu_blk_k[grid_r](h1, M, N, BLOCK_M=16, BLOCK_N=512)
        _soft_blk_k[grid_r](h1, M, N, BLOCK_M=16, BLOCK_N=512)
        _ht_blk_k[grid_r](h1, M, N, BLOCK_M=16, BLOCK_N=512)
        grid2 = (M * C,)
        _mm_blk_k[grid2](h1, self.fc2.weight, self.fc2.bias, out, M, N, C,
                         BLOCK_M=16, BLOCK_N=16, BLOCK_K=64)
        return out
