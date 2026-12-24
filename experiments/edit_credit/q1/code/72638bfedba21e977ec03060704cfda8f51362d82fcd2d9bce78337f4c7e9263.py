import torch
import triton
import triton.language as tl


@triton.jit
def _max_deg2rad_kernel(X_ptr, OUT_ptr,
                        M, N,
                        BLOCK_M: tl.constexpr,
                        BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)

    # Each program handles one row (or a block of rows)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    # Load the tile: (BLOCK_M, BLOCK_N)
    x_tile = tl.load(X_ptr + offs_m[:, None] * N + offs_n[None, :])

    # Max reduction along dim 1 (N dimension)
    x_max = tl.max(x_tile, axis=1)  # shape: (BLOCK_M,)

    # deg2rad: multiply by pi/180
    DEG2RAD = 3.14159265358979323846 / 180.0
    result = x_max * DEG2RAD

    # Store result
    out_mask = offs_m < M
    tl.store(OUT_ptr + offs_m, result, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        M, N = x.shape
        x = x.contiguous()
        out = torch.empty((M,), dtype=x.dtype, device=x.device)

        BLOCK_M = triton.next_power_of_2(M) if M <= 256 else 1
        BLOCK_N = triton.next_power_of_2(N)

        # Launch one program per row block
        grid = (triton.cdiv(M, BLOCK_M),)
        _max_deg2rad_kernel[grid](x, out, M, N,
                                  BLOCK_M=BLOCK_M,
                                  BLOCK_N=BLOCK_N)
        return out
