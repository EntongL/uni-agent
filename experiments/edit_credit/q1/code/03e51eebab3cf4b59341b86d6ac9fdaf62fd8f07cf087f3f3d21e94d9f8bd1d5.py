import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_kernel(X, P, SP, C, BLOCK: tl.constexpr):
    """P[b,c] = mean over the H*W spatial window of X[b,c,h,w].
    X is [B, C, H*W] contiguous (strides C*SP, SP, 1). P is [B, C] (stride C, 1).
    """
    pid = tl.program_id(0)
    Cc = C.to(tl.int64)
    b = pid // Cc
    c = pid % Cc
    base = (b * Cc + c) * SP
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, SP, BLOCK):
        acc += tl.load(X + base + start + offs)
    mean = tl.sum(acc) / SP
    tl.store(P + b * Cc + c, mean)


@triton.jit
def _matmul_kernel(P, O, B, C,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """O[b, m, n] = sum_k P[b, m, k] * P[b, k, n].
    P and O are [B, C, C] contiguous (strides C*C, C, 1).
    Single 1D grid of size (C//BM)*(C//BN)*B; batch derived from flat pid.
    """
    pid = tl.program_id(0)
    nt = C // BLOCK_N
    nm = C // BLOCK_M
    tiles_per_b = nm * nt
    b = pid // tiles_per_b
    rem = pid % tiles_per_b
    pid_m = rem // nt
    pid_n = rem % nt

    b = b.to(tl.int64)
    cc = C.to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    bbase = b * cc * cc
    a_ptrs = P + bbase + offs_m[:, None] * C + offs_k[None, :]
    b_ptrs = P + bbase + offs_k[:, None] * C + offs_n[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, C, BLOCK_K):
        a = tl.load(a_ptrs)
        bmat = tl.load(b_ptrs)
        acc = tl.dot(a, bmat, acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * C

    o_ptrs = O + bbase + offs_m[:, None] * C + offs_n[None, :]
    tl.store(o_ptrs, acc.to(O.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        if isinstance(output_size, (tuple, list)):
            self.oh, self.ow = int(output_size[0]), int(output_size[1])
        else:
            self.oh = int(output_size)
            self.ow = self.oh

    def forward(self, x):
        B, C, H, W = x.shape
        dev = x.device
        dtype = x.dtype

        if self.oh == 1 and self.ow == 1:
            SP = H * W
            BLOCK = 1024
            while SP % BLOCK != 0:
                BLOCK //= 2
            if BLOCK < 1:
                BLOCK = 1
            P = torch.empty((B, C), device=dev, dtype=dtype)
            _pool_kernel[(B * C,)](x, P, SP, C, BLOCK=BLOCK)
        else:
            x = torch.nn.functional.adaptive_avg_pool2d(x, (self.oh, self.ow))
            P = x.view(B, C, self.oh * self.ow).reshape(B, C).contiguous()

        O = torch.empty((B, C), device=dev, dtype=dtype)
        BM = 16
        while BM > 16 and C % BM != 0:
            BM //= 2
        BN = 16
        while BN > 16 and C % BN != 0:
            BN //= 2
        BK = 16
        while BK > 16 and C % BK != 0:
            BK //= 2
        tiles_per_b = (C // BM) * (C // BN)
        grid = (tiles_per_b * B,)
        _matmul_kernel[grid](P, O, B, C, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        return O.view(B, C, 1, 1)
