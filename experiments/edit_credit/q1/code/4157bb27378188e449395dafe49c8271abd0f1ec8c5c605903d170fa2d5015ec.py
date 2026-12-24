import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_transpose_kernel(
    input_ptr, target_ptr, out_ptr,
    num_classes, batch_size,
    BLOCK_C: tl.constexpr, BLOCK_B: tl.constexpr,
):
    # input_log_prob and target_prob are (num_classes, batch_size)
    # We need to compute KLDivLoss on transposed tensors:
    #   input_t = input.transpose(0,1)  -> (batch_size, num_classes)
    #   target_t = target.transpose(0,1) -> (batch_size, num_classes)
    # KLDivLoss(reduction="none"): loss = target * (log(target) - input_log_prob)
    # Output shape: (batch_size, num_classes)
    #
    # out[b, c] = target_t[b, c] * (log(target_t[b, c]) - input_t[b, c])
    #           = target[c, b] * (log(target[c, b]) - input[c, b])
    #
    # So we read from input[c, b] and target[c, b] (original layout),
    # and write to out[b, c] (transposed layout).

    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    b_off = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    c_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    b_mask = b_off < batch_size
    c_mask = c_off < num_classes
    mask = b_mask[:, None] & c_mask[None, :]

    # Read from original (num_classes, batch_size) layout: input[c, b]
    # c varies along axis 1, b varies along axis 0
    inp = tl.load(input_ptr + c_off[None, :] * batch_size + b_off[:, None],
                  mask=mask, other=0.0)
    tgt = tl.load(target_ptr + c_off[None, :] * batch_size + b_off[:, None],
                  mask=mask, other=0.0)

    # KLDivLoss: target * (log(target) - input_log_prob)
    log_tgt = tl.log(tgt)
    loss = tgt * (log_tgt - inp)

    # Write to transposed (batch_size, num_classes) layout: out[b, c]
    tl.store(out_ptr + b_off[:, None] * num_classes + c_off[None, :], loss, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, reduction="none"):
        super().__init__()
        self.reduction = reduction

    def forward(self, input_log_prob: torch.Tensor, target_prob: torch.Tensor) -> torch.Tensor:
        num_classes = input_log_prob.shape[0]
        batch_size = input_log_prob.shape[1]

        # Output is (batch_size, num_classes) — the transposed shape
        out = torch.empty((batch_size, num_classes), dtype=input_log_prob.dtype, device=input_log_prob.device)

        BLOCK_B = 64
        BLOCK_C = 16
        grid = (
            (batch_size + BLOCK_B - 1) // BLOCK_B,
            (num_classes + BLOCK_C - 1) // BLOCK_C,
        )
        _kl_div_loss_transpose_kernel[grid](
            input_log_prob, target_prob, out,
            num_classes, batch_size,
            BLOCK_B=BLOCK_B, BLOCK_C=BLOCK_C,
        )

        return out
