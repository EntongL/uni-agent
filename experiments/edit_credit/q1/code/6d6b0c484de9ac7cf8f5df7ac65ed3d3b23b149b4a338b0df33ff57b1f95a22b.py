import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(
    X, OUT,
    M, N, OUT_N,
    BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)

    r0 = pid * BLOCK_R
    offs_r = r0 + tl.arange(0, BLOCK_R)
    offs_c = tl.arange(0, BLOCK_C)

    # base offset before row r: r*N - r*(r+1)/2  (integer arithmetic)
    base = offs_r * N - offs_r * (offs_r + 1) // 2

    mask_r = offs_r < M
    mask_c = offs_c < N
    triu = (offs_c[None, :] >= offs_r[:, None]) & mask_c[None, :] & mask_r[:, None]

    xval = tl.load(X + offs_r[:, None] * N + offs_c[None, :], mask=triu, other=0.0)

    out_idx = base[:, None] + offs_c[None, :]
    out_mask = triu & (out_idx < OUT_N)
    tl.store(OUT + out_idx, xval, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        flat = x.reshape(-1).contiguous()
        N = flat.numel()
        M = N

        # out_n = M*(N+1)//2 = M*N//2 + M//2 (N even)
        out_n = M * N // 2 + M // 2
        out = torch.empty(out_n, device=x.device, dtype=x.dtype)

        BLOCK_R = 16
        BLOCK_C = 256
        grid = ((M + BLOCK_R - 1) // BLOCK_R,)
        _triu_masked_select_kernel[grid](
            flat, out, M, N, out_n,
            BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C,
        )
        return out
