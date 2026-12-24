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
    # Each program handles one row of M. For each output column j (0..N-1),
    # the flipped source is x[M-1-i][N-1-j].
    i = tl.program_id(0)
    src_i = M - 1 - i
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    src_col = N - 1 - offs
    src = tl.load(x_ptr + src_i * N + src_col, mask=mask)
    val = tl.log(src)
    tl.store(out_ptr + i * N + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK = triton.next_power_of_2(N)
        _log_flip_kernel[(M,)](
            x,
            out,
            M,
            N,
            BLOCK=BLOCK,
        )
        return out
