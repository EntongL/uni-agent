import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_kernel(input_log_prob, target_prob, out,
                         num_classes, batch_size,
                         BLOCK_C: tl.constexpr, BLOCK_B: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)

    c_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    b_off = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)

    c_mask = c_off < num_classes
    b_mask = b_off < batch_size
    mask = c_mask[:, None] & b_mask[None, :]

    # input_log_prob and target_prob are (num_classes, batch_size)
    # Transpose: result[b, c] = f(input_log_prob[c, b], target_prob[c, b])
    # So we load input_log_prob[c, b] and target_prob[c, b]
    # input_log_prob is (num_classes, batch_size), so input_log_prob[c, b]
    # is at offset c * batch_size + b
    inp = tl.load(input_log_prob + c_off[:, None] * batch_size + b_off[None, :],
                  mask=mask, other=0.0)
    tgt = tl.load(target_prob + c_off[:, None] * batch_size + b_off[None, :],
                  mask=mask, other=0.0)

    # KLDivLoss with reduction='none': loss = target * (log_target - input_log_prob)
    # where input_log_prob is the log-probability and target is the probability
    # Actually, PyTorch KLDivLoss: loss(element) = target * (log(target) - input)
    # when input is log-probabilities (log_target=True is default in newer versions)
    # Wait, let me check: nn.KLDivLoss by default has log_target=False
    # With log_target=False: loss = target * (log(target) - input)
    # But the reference uses input_log_prob which is already log_softmax'd
    # and target_prob which is softmax'd
    # So: loss = target_prob * (log(target_prob) - input_log_prob)

    # Actually, PyTorch KLDivLoss formula:
    # If log_target=False (default): loss_i = target_i * (log(target_i) - input_i)
    # If log_target=True: loss_i = exp(target_i) * (target_i - input_i)
    # Default is log_target=False, so:
    # loss = target * (log(target) - input)

    log_tgt = tl.log(tgt)
    loss = tgt * (log_tgt - inp)

    # Store transposed: out[b, c] = loss[c, b]
    # out is (batch_size, num_classes)
    tl.store(out + b_off[None, :] * num_classes + c_off[:, None],
             loss, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, reduction="none"):
        super().__init__()
        self.reduction = reduction

    def forward(self, input_log_prob: torch.Tensor, target_prob: torch.Tensor) -> torch.Tensor:
        num_classes, batch_size = input_log_prob.shape
        out = torch.empty((batch_size, num_classes), device=input_log_prob.device, dtype=input_log_prob.dtype)

        BLOCK_C = 16
        BLOCK_B = 32
        grid = (tl.cdiv(num_classes, BLOCK_C), tl.cdiv(batch_size, BLOCK_B))

        _kl_div_loss_kernel[grid](
            input_log_prob, target_prob, out,
            num_classes, batch_size,
            BLOCK_C=BLOCK_C, BLOCK_B=BLOCK_B,
        )

        return out
