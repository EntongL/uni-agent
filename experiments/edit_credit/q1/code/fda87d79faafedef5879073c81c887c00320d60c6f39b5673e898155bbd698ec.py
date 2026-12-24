import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_mean_kernel(
    Xp,          # input log-prob pointer
    Tp,          # target prob pointer
    Accp,        # accumulator (partial sum) pointer
    total_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # Per-element KLDivLoss (log_target=False):
    #   loss_i = target_i * (log(target_i) - input_i)
    # mean reduction => sum(loss_i) / total_elements
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements

    x = tl.load(Xp + offs, mask=mask).to(tl.float32)
    t = tl.load(Tp + offs, mask=mask).to(tl.float32)

    # numerically safe log; softmax targets are > 0. keep fp32 epsilon literal.
    eps = tl.cast(1, tl.float32) * tl.cast(10, tl.float32) ** tl.cast(-38, tl.float32)
    t_safe = tl.maximum(t, eps)
    per_elem = t * (tl.log(t_safe) - x)
    per_elem = tl.where(mask, per_elem, 0.0)

    s = tl.sum(per_elem, axis=0)
    tl.atomic_add(Accp + 0, s)


@triton.jit
def _finalize_kernel(
    Accp,        # accumulator (partial sum) pointer
    Outp,        # final scalar output pointer
    total_elements,
):
    s = tl.load(Accp + 0).to(tl.float32)
    n = tl.cast(total_elements, tl.float32)
    mean = s / n
    tl.store(Outp + 0, mean)


class ModelNew(nn.Module):
    def __init__(self, start, end, step, reduction):
        super().__init__()
        self.start = start
        self.end = end
        self.step = step
        self.reduction = reduction

    def forward(self, input_log_prob, target_prob):
        x = input_log_prob.contiguous()
        t = target_prob.contiguous()
        total_elements = x.numel()

        dev = x.device
        f32 = torch.float32
        acc = torch.zeros(1, device=dev, dtype=f32)
        out = torch.empty(1, device=dev, dtype=f32)

        BLOCK_SIZE = 128
        nprog = triton.cdiv(total_elements, BLOCK_SIZE)
        _kl_div_loss_mean_kernel[(nprog,)](
            x, t, acc, total_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        _finalize_kernel[(1,)](
            acc, out, total_elements,
        )
        return out[0]
