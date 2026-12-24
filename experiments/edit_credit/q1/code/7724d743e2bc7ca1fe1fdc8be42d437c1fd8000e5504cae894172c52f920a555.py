import torch
import triton
import triton.language as tl


@triton.jit
def _abs_polar_gemm_kernel(
    X, W, B, OUT,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    # W is (N, K); we need W[n, k]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    # Full-precision elementwise matmul (no tl.dot) so the accumulation
    # matches the reference torch.nn.Linear fp32 GEMM.
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B + offs_n)
    acc += bias[None, :]

    # r = abs(x);  real part of polar(r, r) = r * cos(r)
    r = tl.abs(acc)
    val = r * tl.cos(r)

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, val.to(OUT.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.linear.weight
        b = self.linear.bias
        K = x.shape[-1]
        N = w.shape[0]
        x2 = x.reshape(-1, K)
        M = x2.shape[0]

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        # Fixed 8x8 tiles; grid covers the whole (M, N) output.
        BM = 8
        BN = 8
        BK = 8
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _abs_polar_gemm_kernel[grid](
            x2, w, b, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )

        return out.view(x.shape[:-1] + (N,))
