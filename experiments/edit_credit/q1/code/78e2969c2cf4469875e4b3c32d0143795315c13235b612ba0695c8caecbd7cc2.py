import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_diag_kernel(X, Out, W, K, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    wmask = offs < W
    for k in range(pid, K, num):
        row = tl.load(X + k * W + offs, mask=wmask, other=float('-inf'))
        # masked lanes must be -inf so they do not contribute to log-sum-exp
        row = tl.where(wmask, row, float('-inf'))
        maxval = tl.max(row, axis=0)
        exp = tl.exp(row - maxval)
        sumexp = tl.sum(exp, axis=0)
        # log_softmax[k, k] = row[k] - maxval - log(sumexp)
        diag = tl.sum(tl.where(offs == k, row, 0.0), axis=0)
        out_val = diag - maxval - tl.log(sumexp)
        tl.store(Out + k, out_val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, W = x.shape
        K = W if W < M else M
        out = torch.empty(K, device=x.device, dtype=x.dtype)
        _log_softmax_diag_kernel[(256,)](x, out, W, K, BLOCK=64, num_warps=4)
        return out
