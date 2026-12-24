import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_kernel(
    x_ptr, t_ptr, out_ptr,
    C, B,
    BLOCK_B: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # x, t are (C, B) contiguous.  Reference transposes to (B, C) then applies
    # KLDivLoss(reduction='none') elementwise, so output is (B, C) contiguous.
    # out[b, c] = t[c, b] * (log(t[c, b]) - x[c, b])
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    mask_b = offs_b < B
    mask_c = offs_c < C
    mask = mask_b[:, None] & mask_c[None, :]

    # source element (c, b) lives at c*B + b
    src = offs_c[None, :] * B + offs_b[:, None]
    x = tl.load(x_ptr + src, mask=mask, other=0.0)
    t = tl.load(t_ptr + src, mask=mask, other=0.0)

    safe_t = tl.maximum(t, 1e-30)
    loss = t * (tl.log(safe_t) - x)

    # output element (b, c) lives at b*C + c
    dst = offs_b[:, None] * C + offs_c[None, :]
    tl.store(out_ptr + dst, loss, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, reduction="none"):
        super().__init__()
        self.reduction = reduction

    def forward(self, input_log_prob: torch.Tensor, target_prob: torch.Tensor) -> torch.Tensor:
        x = input_log_prob.contiguous()
        t = target_prob.contiguous()
        C, B = x.shape
        out = torch.empty((B, C), device=x.device, dtype=x.dtype)

        BLOCK_B = 16
        BLOCK_C = 16
        grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(C, BLOCK_C))
        _kl_div_loss_kernel[grid](x, t, out, C, B, BLOCK_B=BLOCK_B, BLOCK_C=BLOCK_C)
        return out
