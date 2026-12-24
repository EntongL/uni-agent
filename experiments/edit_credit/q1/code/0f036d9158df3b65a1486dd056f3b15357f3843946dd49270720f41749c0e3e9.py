import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(X, OUT,
                    M, N, K,
                    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_k = offs_k < K
    mask_2d = mask_m[:, None] & mask_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.int8)

    for n0 in tl.range(0, N):
        base = X + (offs_m[:, None] * N + n0) * K + offs_k[None, :]
        x = tl.load(base, mask=mask_2d, other=0.0)
        e = tl.erf(x)
        acc += (e != 0.0).to(tl.int8)

    res = (acc > 0).to(tl.uint8)
    out_base = OUT + offs_m[:, None] * K + offs_k[None, :]
    tl.store(out_base, res, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev = x.device
        M, N, K = x.shape
        out_u8 = torch.empty((M, K), dtype=torch.uint8, device=dev)

        BLOCK_M = 16
        BLOCK_K = 16

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K, BLOCK_K))
        _erf_any_kernel[grid](x, out_u8, M, N, K,
                              BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)
        return out_u8.to(torch.bool)
