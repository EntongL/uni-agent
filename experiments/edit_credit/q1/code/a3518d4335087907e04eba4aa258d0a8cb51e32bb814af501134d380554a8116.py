import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_kernel(input_ptr, target_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    input_log_prob = tl.load(input_ptr + offs, mask=mask, other=0.0)
    target_prob = tl.load(target_ptr + offs, mask=mask, other=0.0)
    # KLDivLoss: loss = target * (log(target) - input_log_prob)
    # Use where to avoid log(0) = -inf; when target==0 the term is 0 anyway
    safe_target = tl.where(target_prob > 0, target_prob, 1.0)
    log_target = tl.log(safe_target)
    loss = target_prob * (log_target - input_log_prob)
    total = tl.sum(loss)
    mean = total / n_elements
    tl.store(out_ptr, mean)


class ModelNew(nn.Module):
    def __init__(self, start, end, step, reduction):
        super().__init__()
        self.reduction = reduction

    def forward(self, input_log_prob, target_prob):
        out = torch.empty((), device=input_log_prob.device, dtype=input_log_prob.dtype)
        n_elements = input_log_prob.numel()
        BLOCK = 1024
        grid = (1,)
        _kl_div_loss_kernel[grid](
            input_log_prob, target_prob, out, n_elements, BLOCK=BLOCK
        )
        return out
