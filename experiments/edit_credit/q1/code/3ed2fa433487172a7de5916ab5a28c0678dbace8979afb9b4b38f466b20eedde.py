import torch
import triton
import triton.language as tl


@triton.jit
def _log_flip_kernel(
    X, Y,
    M, N,
    BLOCK: tl.constexpr,
):
    # Each program handles a tile of the *output* (flipped) layout.
    # out[i, j] = log(x[M - 1 - i, N - 1 - j])
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    total = M * N

    for start in range(pid * BLOCK, total, num * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        i = idx // N
        j = idx % N
        src_i = M - 1 - i
        src_j = N - 1 - j
        x = tl.load(X + src_i * N + src_j, mask=mask)
        y = tl.log(x)
        tl.store(Y + idx, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        y = torch.empty_like(x)
        BLOCK = 256
        grid = (256,)
        _log_flip_kernel[grid](
            x, y,
            M, N,
            BLOCK=BLOCK,
        )
        return y
