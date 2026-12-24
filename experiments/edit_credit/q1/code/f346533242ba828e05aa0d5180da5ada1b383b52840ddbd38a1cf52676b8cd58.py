import torch
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, B, Y,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    comp = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(X + offs_m[:, None] * K + (k + offs_k)[None, :],
                    mask=mask_m[:, None], other=0.0)
        b = tl.load(W + offs_n[None, :] * K + (k + offs_k)[:, None],
                    mask=mask_n[None, :], other=0.0)
        t = tl.sum(a[:, :, None] * b[None, :, :], axis=1)
        y = acc + t
        c = (acc - (y - t)) + (t - (y - acc))
        acc = y
        comp = c
    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]
    acc += comp
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _abs_polar_kernel(Y, OUT, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    y = tl.load(Y + offs, mask=mask, other=0.0)
    r = tl.abs(y)
    c = tl.cos(r)
    s = tl.sin(r)
    tl.store(OUT + offs * 2, r * c, mask=mask)
    tl.store(OUT + offs * 2 + 1, r * s, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        w = self.linear.weight
        b = self.linear.bias
        M, K = x.shape
        N = w.shape[0]
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 16
        BK = 16
        _linear_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, w, b, y, M, N, K, BM=BM, BN=BN, BK=BK)
        out = torch.empty((M, N, 2), device=x.device, dtype=x.dtype)
        total = M * N
        BLOCK_SIZE = 64
        _abs_polar_kernel[(triton.cdiv(total, BLOCK_SIZE),)](
            y, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return torch.view_as_complex(out)
