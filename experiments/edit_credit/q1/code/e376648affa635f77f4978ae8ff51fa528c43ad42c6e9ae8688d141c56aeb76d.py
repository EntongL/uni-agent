import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_diag_kernel(X, Out, M, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    wmask = offs < W
    for m in range(pid, M, num):
        row = tl.load(X + m * W + offs, mask=wmask, other=float('-inf'))
        # masked lanes must be -inf so they do not contribute to log-sum-exp
        row = tl.where(wmask, row, float('-inf'))
        maxval = tl.max(row, axis=0)
        exp = tl.exp(row - maxval)
        sumexp = tl.sum(exp, axis=0)
        # log_softmax[m, m] = row[m] - maxval - log(sumexp)
        diag = tl.sum(tl.where(offs == m, row, 0.0), axis=0)
        out_val = diag - maxval - tl.log(sumexp)
        tl.store(Out + m, out_val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, W = x.shape
        out = torch.empty(M, device=x.device, dtype=x.dtype)
        _log_softmax_diag_kernel[(256,)](x, out, M, W, BLOCK=64, num_warps=4)
        return out
