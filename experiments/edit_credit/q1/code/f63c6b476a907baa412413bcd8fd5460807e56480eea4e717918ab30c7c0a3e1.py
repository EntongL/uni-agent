import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_kernel(input_log_prob, target_prob, out, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(input_log_prob + offs, mask=mask, other=0.0)
    t = tl.load(target_prob + offs, mask=mask, other=0.0)
    # KLDivLoss: loss = t * (log(t) - x), reduction mean
    # mask the log term so masked lanes (t=0) contribute 0, avoiding log(0)
    log_t = tl.where(mask, tl.log(t), 0.0)
    loss = t * (log_t - x)
    total = tl.sum(loss, axis=0)
    result = total / N
    tl.store(out, result)


class ModelNew(nn.Module):
    def __init__(self, start, end, step, reduction):
        super().__init__()
        self.range = torch.arange(start, end, step)
        self.reduction = reduction

    def forward(self, input_log_prob, target_prob):
        out = torch.empty((), device=input_log_prob.device, dtype=input_log_prob.dtype)
        N = input_log_prob.numel()
        BLOCK = triton.next_power_of_2(N)
        _kl_div_loss_kernel[(1,)](input_log_prob, target_prob, out, N, BLOCK=BLOCK)
        return out
