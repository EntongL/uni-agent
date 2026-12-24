import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_isinf_kernel(X, OUT, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    xptr = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(xptr, mask=mask)
    res = tl.math.isinf(x)
    optr = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(optr, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs = torch.squeeze(x)
        # xs shape after squeeze of (1,1,256,256) -> (256,256)
        # Handle general squeezed shape: flatten to 2D for tiling
        orig_shape = xs.shape
        if xs.dim() == 0:
            xs2 = xs.reshape(1, 1)
            M, N = 1, 1
        elif xs.dim() == 1:
            xs2 = xs.reshape(1, -1)
            M, N = 1, xs2.shape[1]
        else:
            lastd = xs.shape[-1]
            xs2 = xs.reshape(-1, lastd)
            M, N = xs2.shape[0], xs2.shape[1]

        out = torch.empty((M, N), device=x.device, dtype=torch.bool)
        BM = min(triton.next_power_of_2(N), 128) if N <= 128 else 64
        BN = min(triton.next_power_of_2(N), 128) if N <= 128 else 64
        # Choose block sizes
        BMb = 64 if M >= 64 else max(1, triton.next_power_of_2(M))
        BNb = 64 if N >= 64 else max(1, triton.next_power_of_2(N))
        grid = (triton.cdiv(M, BMb), triton.cdiv(N, BNb))
        _squeeze_isinf_kernel[grid](xs2, out, M, N, BM=BMb, BN=BNb)

        # Reshape output back to squeezed shape
        if xs.dim() == 0:
            res = out.reshape(())
        else:
            res = out.reshape(orig_shape)
        return res
