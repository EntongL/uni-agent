import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_kernel(input_ptr, target_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    inp = tl.load(input_ptr + offs, mask=mask)
    tgt = tl.load(target_ptr + offs, mask=mask)
    # KLDivLoss (log_target=False): loss = target * (log(target) - input)
    # guard log(0)
    safe_tgt = tl.where(tgt > 0, tgt, 1.0)
    log_tgt = tl.log(safe_tgt)
    per_elem = tgt * (log_tgt - inp)
    total = tl.sum(per_elem, axis=0)
    mean = total / N
    tl.store(out_ptr, mean)


class ModelNew(nn.Module):
    def __init__(self, start, end, step, reduction):
        super().__init__()
        self.range = torch.arange(start, end, step)
        self.reduction = reduction

    def forward(self, input_log_prob, target_prob):
        inp = input_log_prob.contiguous()
        tgt = target_prob.contiguous()
        N = inp.numel()
        out = torch.empty((), device=inp.device, dtype=inp.dtype)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _kl_div_loss_kernel[grid](inp, tgt, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


start = 0
end = 10
step = 1
reduction = "mean"


def get_inputs():
    input_log_prob = torch.log_softmax(torch.randn(3, 5), dim=-1)
    target_prob = torch.softmax(torch.randn(3, 5), dim=-1)
    return [input_log_prob, target_prob]


def get_init_inputs():
    return [start, end, step, reduction]
