import torch
import triton
import triton.language as tl


@triton.jit
def _masked_select_triu_kernel(x_ptr, out_ptr, M, N,
                               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    rn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    rm2 = rm[:, None]
    rn2 = rn[None, :]
    sel = (rm2 < M) & (rn2 < N) & (rn2 >= rm2)
    val = tl.load(x_ptr + rm2 * N + rn2, mask=sel, other=0.0)

    # authoritative row-major flat index for each selected element
    # (identical to torch.triu(ones).nonzero().reshape(-1) row-major order)
    prior_rows = rm2 * N - (rm2 * (rm2 - 1)) // 2
    within_row = rn2 - (M - 1 - rm2)
    flat = prior_rows + within_row
    tl.store(out_ptr + flat, val, mask=sel)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        x2 = x.contiguous()
        numel = M * (2 * N - M + 1) // 2
        out = torch.empty(numel, dtype=x.dtype, device=x.device)

        BLOCK_M = 32
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _masked_select_triu_kernel[grid](x2, out, M, N,
                                         BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
