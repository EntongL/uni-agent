import torch
import triton
import triton.language as tl


@triton.jit
def _linear_abs_polar_kernel(X, W, B, OUT,
                             M, N, K,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float64)
    for k in range(0, K, BK):
        a = tl.load(X + offs_m[:, None] * K + (k + offs_k)[None, :],
                    mask=mask_m[:, None], other=0.0).to(tl.float64)
        b = tl.load(W + offs_n[None, :] * K + (k + offs_k)[:, None],
                    mask=mask_n[None, :], other=0.0).to(tl.float64)
        acc += tl.dot(a, b)
    bias = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float64)
    acc += bias[None, :]
    r = tl.abs(acc)
    c = tl.cos(r)
    s = tl.sin(r)
    re = (r * c).to(tl.float32)
    im = (r * s).to(tl.float32)
    base = OUT + (offs_m[:, None] * N + offs_n[None, :]) * 2
    tl.store(base, re, mask=mask_m[:, None] & mask_n[None, :])
    tl.store(base + 1, im, mask=mask_m[:, None] & mask_n[None, :])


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
        buf = torch.empty((M, N, 2), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 16
        BK = 16
        _linear_abs_polar_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, w, b, buf, M, N, K, BM=BM, BN=BN, BK=BK)
        return torch.view_as_complex(buf)
