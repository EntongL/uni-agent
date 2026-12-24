import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(
    X,
    OUT,
    M,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)

    # offset of row `row` in the flat (row-major) output = sum_{i<row} max(N-i, 0).
    #   row <= N : row*N - row*(row-1)//2
    #   row  > N : N*(N+1)//2   (only reachable when M > N)
    off_le = row * N - (row * (row - 1)) // 2
    off_gt = (N * (N + 1)) // 2
    base = tl.where(row <= N, off_le, off_gt).to(tl.int64)

    # kept cols are row..N-1, count k = N - row (may be <= 0 when row >= N).
    k = N - row

    offs = tl.arange(0, BLOCK_SIZE)
    for start in tl.range(0, k, BLOCK_SIZE):
        m = (start + offs) < k
        col = row + start + offs          # source column in X
        val = tl.load(X + row * N + col, mask=m)
        out_pos = base + start + offs     # flat output position
        tl.store(OUT + out_pos, val, mask=m)


class ModelNew(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        # total kept = sum_{i=0}^{M-1} max(N-i, 0)
        if M <= N:
            r = M
        else:
            r = N
        total = r * N - (r * (r - 1)) // 2
        out = torch.empty(total, dtype=x.dtype, device=x.device)
        grid = (M,)
        _triu_masked_select_kernel[grid](x, out, M, N, BLOCK_SIZE=64)
        return out
