import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_kernel(x_ptr, target_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, numel, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask)
        target = tl.load(target_ptr + offs, mask=mask)
        sig = tl.sigmoid(x)
        # Safe KLDivLoss (log_target=False): loss = target * (log(target) - input)
        # Guard target == 0 to avoid 0 * log(0) = NaN (torch defines this term as 0).
        safe_target = tl.where(target > 0, target, 1.0)
        log_target = tl.log(safe_target)
        term = target * (log_target - sig)
        term = tl.where(target > 0, term, 0.0)
        total += term
    tl.store(out_ptr, tl.sum(total))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        numel = x.numel()
        out = torch.empty(1, device=x.device, dtype=torch.float32)
        BLOCK = 256
        grid = (1,)
        _kl_div_loss_kernel[grid](x, target, out, numel, BLOCK=BLOCK)
        result = out / numel
        return result
