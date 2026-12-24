import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(
    X, OUT,
    M, N, OUT_N,
    RB: tl.constexpr,
):
    pid = tl.program_id(0)
    r0 = pid * RB
    offs_r = r0 + tl.arange(0, RB)
    mr = offs_r < M
    # out base for row r: r*N - r*(r+1)/2
    out_base = offs_r * N - offs_r * (offs_r + 1) // 2
    base_ptr = X + offs_r * N

    for c in range(r0, N):
        m = (c >= offs_r) & mr
        val = tl.load(base_ptr + c, mask=m, other=0.0)
        idx = out_base + c
        sm = m & (idx < OUT_N)
        tl.store(OUT + idx, val, mask=sm)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1).contiguous()
        N = flat.numel()
        M = N

        # out_n = M*(N+1)//2 = M*N//2 + M//2 (N even)
        out_n = M * N // 2 + M // 2
        out = torch.empty(out_n, device=x.device, dtype=x.dtype)

        # Largest power-of-two tile that divides N (so the column loop stays a
        # static Python range) and keeps the 2D-free row tile within launch
        # limits. ROW_BLOCK programs per tile; grid = N/ROW_BLOCK.
        RB = 1
        while RB < 256 and (N % (RB * 2) == 0):
            RB *= 2
        grid = (N // RB,)
        _triu_masked_select_kernel[grid](
            flat, out, M, N, out_n,
            RB=RB,
        )
        return out
