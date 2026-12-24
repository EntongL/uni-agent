import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_transpose_kernel(
    input_ptr,
    target_ptr,
    out_ptr,
    C,  # num_classes (dim 0 of input)
    B,  # batch_size (dim 1 of input)
    BLOCK_C: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)

    mask_c = offs_c < C
    mask_b = offs_b < B
    mask = mask_c[:, None] & mask_b[None, :]

    # input_log_prob has shape (C, B); element (c, b) at c*B + b
    in_off = offs_c[:, None] * B + offs_b[None, :]
    tgt_off = offs_c[:, None] * B + offs_b[None, :]

    inp = tl.load(input_ptr + in_off, mask=mask, other=0.0)
    tgt = tl.load(target_ptr + tgt_off, mask=mask, other=0.0)

    # KLDivLoss(reduction="none"): loss = target * (log(target) - input)
    # target is a probability (>=0); guard log(0)
    safe_tgt = tl.where(tgt > 0.0, tgt, 1.0)
    log_tgt = tl.log(safe_tgt)
    loss = tgt * (log_tgt - inp)

    # output shape (B, C); element (b, c) at b*C + c
    out_off = offs_b[None, :] * C + offs_c[:, None]
    tl.store(out_ptr + out_off, loss, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, reduction="none"):
        super().__init__()
        self.reduction = reduction

    def forward(self, input_log_prob: torch.Tensor, target_prob: torch.Tensor) -> torch.Tensor:
        C, B = input_log_prob.shape
        out = torch.empty((B, C), device=input_log_prob.device, dtype=input_log_prob.dtype)

        BLOCK_C = 16
        BLOCK_B = 16
        grid = (triton.cdiv(C, BLOCK_C), triton.cdiv(B, BLOCK_B))
        _kl_div_loss_transpose_kernel[grid](
            input_log_prob,
            target_prob,
            out,
            C,
            B,
            BLOCK_C=BLOCK_C,
            BLOCK_B=BLOCK_B,
        )
        return out
