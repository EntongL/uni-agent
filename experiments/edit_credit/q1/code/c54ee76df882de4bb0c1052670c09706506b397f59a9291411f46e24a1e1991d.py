import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_kernel(X, P, H, W, SP, BLOCK: tl.constexpr):
    """Compute P[b,c] = mean over the HxW spatial window of X[b,c,h,w].
    One program handles one (b,c) channel slice by tiling the spatial dim.
    SP = H*W is a multiple of BLOCK.
    """
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * SP
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, SP, BLOCK):
        v = tl.load(X + base + start + offs)
        acc += v
    mean = tl.sum(acc) / SP
    tl.store(P + pid, mean)


@triton.jit
def _matmul_kernel(P, O, M, N,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """O[b, m, n] = sum_k P[b, m, k] * P[b, k, n] for all b.
    Grid = (M//BLOCK_M, N//BLOCK_N, B). P is [B, M, N] contiguous.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    pbase = b * M * N
    a_ptrs = P + pbase + offs_m[:, None] * N + offs_k[None, :]
    b_ptrs = P + pbase + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, N, BLOCK_K):
        a = tl.load(a_ptrs)
        bmat = tl.load(b_ptrs)
        acc = tl.dot(a, bmat, acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * N

    obase = b * M * N
    o_ptrs = O + obase + offs_m[:, None] * N + offs_n[None, :]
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
            # pick a power-of-two block that divides SP
            BLOCK = 1024
            while SP % BLOCK != 0:
                BLOCK //= 2
            if BLOCK < 1:
                BLOCK = 1
            P = torch.empty((B, C, 1, 1), device=dev, dtype=dtype)
            _pool_kernel[(B * C,)](x, P, H, W, SP, BLOCK=BLOCK)
        else:
            # fallback: adaptive avg pool via torch then Triton matmul
            x = torch.nn.functional.adaptive_avg_pool2d(x, (self.oh, self.ow))
            P = x.view(B, C, self.oh * self.ow).contiguous()

        M = P.shape[1]
        N = P.shape[2]
        O = torch.empty((B, M, N), device=dev, dtype=dtype)
        BM = 16
        while BM > 16 and M % BM != 0:
            BM //= 2
        BN = 16
        while BN > 16 and N % BN != 0:
            BN //= 2
        BK = 16
        while BK > 16 and N % BK != 0:
            BK //= 2
        grid = (M // BM, N // BN, B)
        _matmul_kernel[grid](P, O, M, N, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        return O
