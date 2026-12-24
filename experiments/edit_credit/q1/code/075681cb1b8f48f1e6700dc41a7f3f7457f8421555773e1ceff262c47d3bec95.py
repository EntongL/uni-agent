import torch
import triton
import triton.language as tl


@triton.jit
def _row_logsoftmax_argmax(X, OUT,
                           K,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    x = tl.load(X + row * K + offs, mask=mask, other=float("-inf"))
    # log_softmax along row (dim=1)
    mx = tl.max(x, 0)
    lse = mx + tl.log(tl.sum(tl.exp(x - mx), 0))
    lx = x - lse
    # argmax of log_softmax row == argmax of raw row (monotonic transform)
    val = tl.max(lx, 0)
    arg_idx = tl.argmax(lx, 0)
    # match torch.argmax first-max tie-break already handled by tl.argmax lowest index
    tl.store(OUT + row, arg_idx.to(OUT.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, K = x.shape
        out = torch.empty((B,), device=x.device, dtype=torch.int64)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _row_logsoftmax_argmax[(B,)](x, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
