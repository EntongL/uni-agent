import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_kernel(
    x_ptr, t_ptr, out_ptr,
    C, B,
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

    # x is (C, B) contiguous; element (c, b) at c*B + b
    x = tl.load(x_ptr + offs_c[:, None] * B + offs_b[None, :], mask=mask, other=0.0)
    t = tl.load(t_ptr + offs_c[:, None] * B + offs_b[None, :], mask=mask, other=0.0)

    # KLDivLoss(reduction='none'): loss = t * (log(t) - x)
    # t is a softmax output in (0,1); guard log(t)
    safe_t = tl.maximum(t, 1e-30)
    loss = t * (tl.log(safe_t) - x)

    tl.store(out_ptr + offs_c[:, None] * B + offs_b[None, :], loss, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, reduction="none"):
        super().__init__()
        self.reduction = reduction

    def forward(self, input_log_prob: torch.Tensor, target_prob: torch.Tensor) -> torch.Tensor:
        x = input_log_prob.contiguous()
        t = target_prob.contiguous()
        C, B = x.shape
        out = torch.empty_like(x)

        BLOCK_C = 16
        BLOCK_B = 16
        grid = (triton.cdiv(C, BLOCK_C), triton.cdiv(B, BLOCK_B))
        _kl_div_loss_kernel[grid](x, t, out, C, B, BLOCK_C=BLOCK_C, BLOCK_B=BLOCK_B)
        return out
