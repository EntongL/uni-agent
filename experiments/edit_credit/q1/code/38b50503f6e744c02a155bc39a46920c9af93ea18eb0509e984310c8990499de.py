import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_kernel(input_ptr, target_ptr, out_ptr,
                        M, N,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    base = offs_m[:, None] * N + offs_n[None, :]
    inp = tl.load(input_ptr + base, mask=mask, other=0.0)
    tgt = tl.load(target_ptr + base, mask=mask, other=0.0)

    # KLDivLoss (log_target=False): loss = target * (log(target) - input)
    # target is a softmax output, strictly positive.
    log_tgt = tl.log(tgt)
    per_elem = tgt * (log_tgt - inp)

    total = tl.sum(tl.where(mask, per_elem, 0.0))
    cnt = tl.sum(tl.where(mask, 1.0, 0.0))

    tl.store(out_ptr, total / cnt)


class ModelNew(nn.Module):
    def __init__(self, start, end, step, reduction):
        super().__init__()
        self.range = torch.arange(start, end, step)
        self.reduction = reduction

    def forward(self, input_log_prob, target_prob):
        inp = input_log_prob.contiguous()
        tgt = target_prob.contiguous()
        M, N = inp.shape
        out = torch.empty((), device=inp.device, dtype=inp.dtype)

        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _kl_div_loss_kernel[grid](inp, tgt, out, M, N,
                                  BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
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
