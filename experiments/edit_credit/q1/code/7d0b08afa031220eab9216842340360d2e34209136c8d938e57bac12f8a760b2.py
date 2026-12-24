import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_dim1_kernel(
    X_ptr, O_ptr,
    K, C,
    TILE_K: tl.constexpr, TILE_C: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_c = pid_c * TILE_C + tl.arange(0, TILE_C)
    mask_c = offs_c < C
    c0 = pid_b * K * C + offs_c  # base index (b,0,c)

    acc = tl.zeros((TILE_C,), dtype=tl.int1)
    k0 = 0
    while k0 < K:
        offs_k = k0 + tl.arange(0, TILE_K)
        mask_k = offs_k < K
        mask = mask_k[:, None] & mask_c[None, :]
        ptr = X_ptr + (c0[None, :] + offs_k[:, None] * C)
        x = tl.load(ptr, mask=mask, other=0.0)
        v = tl.erf(x)
        nz = (v != 0.0) & mask
        nz_c = tl.sum(tl.where(nz, 1, 0), axis=0)
        acc = acc | (nz_c != 0)
        k0 += TILE_K

    oidx = pid_b * C + offs_c
    tl.store(O_ptr + oidx, acc, mask=mask_c)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, K, C = x.shape
        out = torch.empty((B, C), dtype=torch.bool, device=x.device)
        TILE_K = 32
        TILE_C = 64
        grid = (B, triton.cdiv(C, TILE_C))
        _erf_any_dim1_kernel[grid](
            x, out, K, C,
            TILE_K=TILE_K, TILE_C=TILE_C,
        )
        return out
