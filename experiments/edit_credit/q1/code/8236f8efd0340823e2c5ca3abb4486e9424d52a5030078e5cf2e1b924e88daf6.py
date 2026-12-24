import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, M, N, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    e = (pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)).to(tl.int32)

    # ---- select upper-triangular (incl. diag) elements in row-major order ----
    # Row m contributes N-m kept elements (cols c >= m).
    # Cumulative kept count after row m: cum(m) = M*(N+1)/2 - m*(N-m+1)/2  (exact, M<=N).
    # Element e is in row m iff cum(m-1) <= e < cum(m).
    m = tl.arange(0, M)
    c = tl.arange(0, N)
    cnt = N - m                                                    # kept per row, (M,)
    cum = M * (N + 1) // 2 - m * cnt // 2                          # cum(m), (M,)
    lo = tl.where(m == 0, 0, cum - cnt)                            # cum(m-1), (M,)
    kept = (e[:, None] < cum[None, :]) & (e[:, None] >= lo[None, :])
    kept = tl.where(kept, 1, 0)
    row_of_e = tl.sum(kept * m[None, :], 1).to(tl.int32)
    col_of_e = tl.sum(kept * c[None, :], 1).to(tl.int32)

    valid = e < numel
    src32 = row_of_e * N + col_of_e
    src = tl.where(valid, src32, 0)
    val = tl.load(x_ptr + src.to(tl.int64), mask=valid)
    tl.store(out_ptr + e.to(tl.int64), val, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        M, N = x.shape
        numel = N * (N + 1) // 2
        out = torch.empty(numel, dtype=x.dtype, device=x.device)
        if numel == 0:
            return out
        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _triu_masked_select_kernel[grid](x, out, M, N, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
