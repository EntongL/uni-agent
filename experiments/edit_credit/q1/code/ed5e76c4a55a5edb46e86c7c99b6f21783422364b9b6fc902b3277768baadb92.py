import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_none_kernel(
    input_log_prob_ptr,   # [C, B] contiguous (row-major)
    target_prob_ptr,      # [C, B] contiguous (row-major)
    out_ptr,              # [B, C] contiguous (row-major)
    C,                    # num_classes (rows of the transposed tensor)
    B,                    # batch_size (cols of the transposed tensor)
    BLOCK_C: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    # Each program handles a [BLOCK_C, BLOCK_B] tile of the transposed [B, C]
    # output.  The transposed element out[b, c] == input_log_prob[c, b] and
    # target_prob[c, b] in the original [C, B] row-major layout, so the
    # transposed load is input_log_prob_ptr + c * B + b.
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)

    mask_c = offs_c < C
    mask_b = offs_b < B
    mask2d = mask_c[:, None] & mask_b[None, :]

    # Transposed gather: [BLOCK_C, BLOCK_B] tile of the [C, B] source.
    src_offs = offs_c[:, None] * B + offs_b[None, :]
    x = tl.load(input_log_prob_ptr + src_offs, mask=mask2d, other=0.0).to(tl.float32)
    t = tl.load(target_prob_ptr + src_offs, mask=mask2d, other=0.0).to(tl.float32)

    # KLDivLoss(reduction="none"), log_target=False:
    #   loss = target * (log(target) - input_log_prob)
    # target_prob is a softmax output in (0, 1), so log(target) is finite.
    loss = t * (tl.log(t) - x)

    # Transposed scatter into the [B, C] row-major output: out[b, c] at b * C + c.
    dst_offs = offs_b[None, :] * C + offs_c[:, None]
    tl.store(out_ptr + dst_offs, loss.to(out_ptr.dtype.element_ty), mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, reduction="none"):
        super().__init__()
        self.reduction = reduction

    def forward(self, input_log_prob: torch.Tensor, target_prob: torch.Tensor) -> torch.Tensor:
        # Reference transposes both [C, B] tensors to [B, C] then applies
        # KLDivLoss(reduction="none") -> a [B, C] tensor.
        C, B = input_log_prob.shape
        input_log_prob = input_log_prob.contiguous()
        target_prob = target_prob.contiguous()

        out = torch.empty((B, C), device=input_log_prob.device, dtype=input_log_prob.dtype)

        BLOCK_C = 32
        BLOCK_B = 32
        grid = (triton.cdiv(C, BLOCK_C), triton.cdiv(B, BLOCK_B))
        _kl_div_loss_none_kernel[grid](
            input_log_prob, target_prob, out, C, B,
            BLOCK_C=BLOCK_C, BLOCK_B=BLOCK_B,
        )
        return out
