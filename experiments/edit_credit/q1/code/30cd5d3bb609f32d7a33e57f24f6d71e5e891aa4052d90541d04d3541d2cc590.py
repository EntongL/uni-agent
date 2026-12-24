import torch
import triton
import triton.language as tl


@triton.jit
def _abs_cumsum_kernel(X, OUT, M, D0,
                       TILE_M: tl.constexpr, BLOCK_D0: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * TILE_M + tl.arange(0, TILE_M)
    offs_d = tl.arange(0, BLOCK_D0)
    x_ptrs = X + offs_d[:, None] * M + offs_m[None, :]
    mask = (offs_d[:, None] < D0) & (offs_m[None, :] < M)
    x = tl.load(x_ptrs, mask=mask, other=0.0)
    x = tl.abs(x)
    cs = tl.cumsum(x, 0)
    out_ptrs = OUT + offs_d[:, None] * M + offs_m[None, :]
    tl.store(out_ptrs, cs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        D0 = x_shape[0]
        M = x.numel() // D0
        x2 = x.reshape(D0, M)
        out2 = torch.empty_like(x2)
        TILE_M = 4
        BLOCK_D0 = triton.next_power_of_2(max(int(D0), 1))
        grid = (triton.cdiv(M, TILE_M),)
        _abs_cumsum_kernel[grid](x2, out2, M, D0,
                                 TILE_M=TILE_M, BLOCK_D0=BLOCK_D0)
        return out2.reshape(x_shape)
