import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_kernel(
    input_ptr, target_ptr, out_ptr,
    num_classes, batch_size,
    BLOCK_C: tl.constexpr, BLOCK_B: tl.constexpr,
):
    # input_log_prob and target_prob are (num_classes, batch_size)
    # KLDivLoss(reduction="none"): loss = target * (log(target) - input_log_prob)
    # elementwise, no reduction
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)

    c_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    b_off = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)

    c_mask = c_off < num_classes
    b_mask = b_off < batch_size
    mask = c_mask[:, None] & b_mask[None, :]

    # input is (num_classes, batch_size); access [c, b]
    inp = tl.load(input_ptr + c_off[:, None] * batch_size + b_off[None, :],
                  mask=mask, other=0.0)
    tgt = tl.load(target_ptr + c_off[:, None] * batch_size + b_off[None, :],
                  mask=mask, other=0.0)

    # KLDivLoss: target * (log(target) - input_log_prob)
    # target is a probability (softmax output), so log(target) is safe where target>0
    log_tgt = tl.log(tgt)
    loss = tgt * (log_tgt - inp)

    tl.store(out_ptr + c_off[:, None] * batch_size + b_off[None, :], loss, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, reduction="none"):
        super().__init__()
        self.reduction = reduction

    def forward(self, input_log_prob: torch.Tensor, target_prob: torch.Tensor) -> torch.Tensor:
        # Transpose input_log_prob and target_prob (num_classes, batch_size) -> (batch_size, num_classes)
        input_log_prob_t = torch.transpose(input_log_prob, 0, 1)
        target_prob_t = torch.transpose(target_prob, 0, 1)

        num_classes = input_log_prob.shape[0]
        batch_size = input_log_prob.shape[1]

        # Compute KLDivLoss on the original (num_classes, batch_size) layout,
        # then transpose the result to match the reference output shape.
        out = torch.empty((num_classes, batch_size), dtype=input_log_prob.dtype, device=input_log_prob.device)

        BLOCK_C = 16
        BLOCK_B = 64
        grid = (
            (num_classes + BLOCK_C - 1) // BLOCK_C,
            (batch_size + BLOCK_B - 1) // BLOCK_B,
        )
        _kl_div_loss_kernel[grid](
            input_log_prob, target_prob, out,
            num_classes, batch_size,
            BLOCK_C=BLOCK_C, BLOCK_B=BLOCK_B,
        )

        # Transpose result to (batch_size, num_classes) to match reference
        return torch.transpose(out, 0, 1)
