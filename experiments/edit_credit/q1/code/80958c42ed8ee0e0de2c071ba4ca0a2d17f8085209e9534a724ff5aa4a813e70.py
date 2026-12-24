import torch
import triton
import triton.language as tl


@triton.jit
def _log_flip_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    total = M * N

    # Loop tiles with tl.num_programs(0) to cover the whole flattened tensor.
    for start in range(pid * BLOCK, total, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        flat = tl.load(x_ptr + offs, mask=mask)
        vals = tl.log(flat)
        # Flip along dims [0, 1]: out[m, n] = log(x[M-1-m, N-1-n])
        out_idx = (M - 1 - (offs // N)) * N + (N - 1 - (offs % N))
        tl.store(out_ptr + out_idx, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        total = M * N
        BLOCK = 256
        grid = (256,)
        _log_flip_kernel[grid](
            x,
            out,
            M,
            N,
            BLOCK=BLOCK,
        )
        return out
