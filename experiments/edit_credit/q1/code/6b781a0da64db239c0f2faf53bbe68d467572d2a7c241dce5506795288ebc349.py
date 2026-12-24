import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # x: [M, K], w1: [N, K], b1: [N] -> h = relu(x @ w1.T + b1)  h: [M, N]
    # w2: [K, N], b2: [K] -> y = h @ w2.T + b2  y: [M, K]
    pid = tl.program_id(0)
    num_n = N // BLOCK_N
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M

    # accumulate h block: [BLOCK_M, BLOCK_N]
    h = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x_blk = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                        mask=m_mask[:, None], other=0.0)
        w1_blk = tl.load(w1_ptr + offs_n[:, None] * K + offs_k[None, :])
        h += tl.dot(x_blk, tl.trans(w1_blk))
    b1 = tl.load(b1_ptr + offs_n)
    h = tl.maximum(h + b1[None, :], 0.0)

    # accumulate y block: [BLOCK_M, BLOCK_K] over N
    y = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    for n0 in range(0, N, BLOCK_N):
        offs_nn = n0 + tl.arange(0, BLOCK_N)
        h_blk = tl.load(out_ptr + offs_m[:, None] * N + offs_nn[None, :],
                        mask=m_mask[:, None], other=0.0)
        w2_blk = tl.load(w2_ptr + offs_nn[:, None] * N + offs_n[None, :])
        y += tl.dot(h_blk, tl.trans(w2_blk))
    b2 = tl.load(b2_ptr + offs_n)
    y = y + b2[None, :]
    y = tl.minimum(tl.maximum(y, 0.0), 1.0)
    tl.store(out_ptr + offs_m[:, None] * K + offs_n[None, :], y,
             mask=m_mask[:, None])


@triton.jit
def _fused_module_clamp_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # Stage h to a scratch region is avoided; do two-pass in one program.
    # h = relu(x @ w1.T + b1) computed fully for this m-block, then y.
    pid = tl.program_id(0)
    pid_m = pid

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M

    # compute full h row-block [BLOCK_M, N] in chunks and store to out (temp)
    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        h = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            x_blk = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                            mask=m_mask[:, None], other=0.0)
            w1_blk = tl.load(w1_ptr + offs_n[:, None] * K + offs_k[None, :])
            h += tl.dot(x_blk, tl.trans(w1_blk))
        b1 = tl.load(b1_ptr + offs_n)
        h = tl.maximum(h + b1[None, :], 0.0)
        tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], h,
                 mask=m_mask[:, None])

    # now compute y = clamp(h @ w2.T + b2)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        y = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
        for n0 in range(0, N, BLOCK_N):
            offs_nn = n0 + tl.arange(0, BLOCK_N)
            h_blk = tl.load(out_ptr + offs_m[:, None] * N + offs_nn[None, :],
                            mask=m_mask[:, None], other=0.0)
            w2_blk = tl.load(w2_ptr + offs_nn[:, None] * N + offs_k[None, :])
            y += tl.dot(h_blk, tl.trans(w2_blk))
        b2 = tl.load(b2_ptr + offs_k)
        y = y + b2[None, :]
        y = tl.minimum(tl.maximum(y, 0.0), 1.0)
        tl.store(out_ptr + offs_m[:, None] * K + offs_k[None, :], y,
                 mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.module_dict = module_dict

    def forward(self, x):
        x = x.contiguous()
        linear1 = self.module_dict["linear1"]
        linear2 = self.module_dict["linear2"]
        w1 = linear1.weight.contiguous()
        b1 = linear1.bias.contiguous()
        w2 = linear2.weight.contiguous()
        b2 = linear2.bias.contiguous()

        M = x.shape[0]
        K = self.in_features
        N = self.out_features

        h = torch.empty((M, N), device=x.device, dtype=torch.float32)
        out = torch.empty((M, K), device=x.device, dtype=torch.float32)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        grid = (M // BLOCK_M,)
        _fused_module_clamp_kernel[grid](
            x, w1, b1, w2, b2, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
