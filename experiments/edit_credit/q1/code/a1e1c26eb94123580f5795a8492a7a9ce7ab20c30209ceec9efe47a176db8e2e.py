import torch
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_argmax_kernel(X, OUT,
                              M, N,
                              BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    base = X + row * N
    x = tl.load(base + offs_n, mask=mask, other=float('-inf'))

    # log_softmax along dim=1
    mx = tl.max(x, 0)
    # sumexp with masked lanes contributing 0
    se = tl.sum(tl.exp(x - mx), 0)
    ls = x - mx - tl.log(se)

    # argmax over log_softmax == argmax over x (monotonic), first max index
    # track first occurrence of the maximum
    is_max = (ls == tl.max(ls, 0)) & mask
    # index of first True lane
    idx = tl.where(is_max, offs_n, BLOCK_N)
    first_idx = tl.min(idx, 0)

    out_off = OUT + row
    tl.store(out_off, first_idx.to(tl.int64))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), device=x.device, dtype=torch.int64)
        BLOCK_N = triton.next_power_of_2(N)
        _logsoftmax_argmax_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
