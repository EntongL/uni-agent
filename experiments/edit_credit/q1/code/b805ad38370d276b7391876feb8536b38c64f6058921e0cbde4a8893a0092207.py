import torch
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_argmax_kernel(X, Out,
                              NC,               # num classes (dim=1)
                              BLOCK_NC: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * NC
    offs = tl.arange(0, BLOCK_NC)
    mask = offs < NC

    x = tl.load(base + offs, mask=mask, other=float('-inf'))

    # numerically stable log_softmax per row
    m = tl.max(x, 0)
    # sum exp(x - m)
    sp = tl.sum(tl.exp(x - m), 0)
    lse = m + tl.log(sp)
    # log_softmax values
    ls = x - lse

    # argmax of log_softmax == argmax of x, but compute on ls to match reference exactly
    # argmax tie-break: first (lowest) index wins, matching torch.argmax
    best_val = tl.max(tl.where(mask, ls, float('-inf')), 0)
    # indices where ls equals best_val; pick minimum index
    is_best = mask & (ls == best_val)
    # minimum offs among is_best: use where to a large value then min
    cand = tl.where(is_best, offs, BLOCK_NC)
    arg = tl.min(cand, 0)

    tl.store(Out + row, arg)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, NC = x.shape
        out = torch.empty((B,), device=x.device, dtype=torch.int64)
        BLOCK_NC = triton.next_power_of_2(NC)
        _logsoftmax_argmax_kernel[(B,)](x, out, NC, BLOCK_NC=BLOCK_NC)
        return out
