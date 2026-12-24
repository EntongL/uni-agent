import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_kernel(pred, target, out, reduction_ratio, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    p = tl.load(pred + row * N + offs, mask=mask, other=float('-inf'))
    t = tl.load(target + row * N + offs, mask=mask, other=0.0)
    # log_softmax(pred)
    p_max = tl.max(p, axis=0)
    p_exp = tl.exp(p - p_max)
    p_sum = tl.sum(p_exp, axis=0)
    log_softmax_p = tl.log(p_exp / p_sum)
    # softmax(target)
    t_max = tl.max(t, axis=0)
    t_exp = tl.exp(t - t_max)
    t_sum = tl.sum(t_exp, axis=0)
    softmax_t = t_exp / t_sum
    # KLDivLoss(reduction="none"): target * (log_softmax - log(target))
    # target is softmax so > 0
    loss = softmax_t * (log_softmax_p - tl.log(softmax_t))
    loss = tl.where(mask, loss, 0.0)
    result = tl.sum(loss, axis=0) / reduction_ratio
    tl.store(out + row, result)


class ModelNew(nn.Module):
    def __init__(self, reduction_ratio):
        super().__init__()
        self.reduction_ratio = reduction_ratio

    def forward(self, pred, target):
        batch_size, N = pred.shape
        out = torch.empty(batch_size, device=pred.device, dtype=pred.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _kl_div_loss_kernel[(batch_size,)](
            pred, target, out, self.reduction_ratio, N, BLOCK_N=BLOCK_N
        )
        return out
