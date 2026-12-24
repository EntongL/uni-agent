import torch
import triton
import triton.language as tl


@triton.jit
def _abs_cumsum_kernel(X, OUT,
                       M, N,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_n = tl.program_id(0)
    offsets_m = tl.arange(0, BLOCK_M)
    offsets_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_2d = (offsets_m[:, None] < M) & (offsets_n[None, :] < N)

    x = tl.load(X + offsets_m[:, None] * N + offsets_n[None, :], mask=mask_2d, other=0.0)
    x = tl.abs(x)
    cs = tl.cumsum(x, axis=0)
    tl.store(OUT + offsets_m[:, None] * N + offsets_n[None, :], cs, mask=mask_2d)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        M = orig_shape[0]
        N = x.numel() // M
        x_2d = x.reshape(M, N)
        out_2d = torch.empty_like(x_2d)

        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = 16
        grid = (triton.cdiv(N, BLOCK_N),)
        _abs_cumsum_kernel[grid](x_2d, out_2d, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)

        return out_2d.reshape(orig_shape)
