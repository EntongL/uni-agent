import torch
import triton
import triton.language as tl


@triton.jit
def _abs_cumsum_kernel(X, OUT,
                       M, N,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_n = tl.program_id(0)
    col_start = pid_n * BLOCK_N

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    mask_m = offs_m < M

    # 2D pointers: X[i, c] at offset i * N + c
    pointers = X + offs_m[:, None] * N + (col_start + offs_n)[None, :]

    mask = mask_m[:, None]  # [BLOCK_M, 1] broadcasts to [BLOCK_M, BLOCK_N]

    x = tl.load(pointers, mask=mask, other=0.0)
    x = tl.abs(x)
    x_cum = tl.cumsum(x, axis=0)

    out_pointers = OUT + offs_m[:, None] * N + (col_start + offs_n)[None, :]
    tl.store(out_pointers, x_cum, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        M = orig_shape[0]  # 10
        N = x.numel() // M  # 3*256*256 = 196608

        x_2d = x.reshape(M, N)
        out = torch.empty_like(x_2d)

        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = 256

        grid = (N // BLOCK_N,)

        _abs_cumsum_kernel[grid](
            x_2d, out,
            M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )

        return out.reshape(orig_shape)
