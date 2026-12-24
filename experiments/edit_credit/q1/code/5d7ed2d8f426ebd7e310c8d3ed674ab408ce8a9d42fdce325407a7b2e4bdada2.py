import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_kernel(input_log_prob, target_prob, output,
                   num_classes, batch_size,
                   BLOCK_SIZE: tl.constexpr):
    # Each program handles one batch element (column of transposed = row orig)
    # transposed[b, c] = orig[c, b]
    b = tl.program_id(0)
    offset_c = tl.arange(0, BLOCK_SIZE)
    mask = offset_c < num_classes
    # load orig[c, b] -> input_log_prob[c, batch_size]
    inp = tl.load(input_log_prob + offset_c * batch_size + b, mask=mask)
    tgt = tl.load(target_prob + offset_c * batch_size + b, mask=mask)
    # KLDivLoss elementwise: target * (log(target) - input)
    loss = tgt * (tl.log(tgt) - inp)
    # store to output[b, c]
    tl.store(output + b * num_classes + offset_c, loss, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, reduction="none"):
        super().__init__()
        self.reduction = reduction

    def forward(self, input_log_prob: torch.Tensor, target_prob: torch.Tensor) -> torch.Tensor:
        num_classes, batch_size = input_log_prob.shape
        output = torch.empty((batch_size, num_classes), device=input_log_prob.device, dtype=input_log_prob.dtype)
        BLOCK_SIZE = triton.next_power_of_2(num_classes)
        _kl_div_kernel[(batch_size,)](input_log_prob, target_prob, output,
                                      num_classes, batch_size,
                                      BLOCK_SIZE=BLOCK_SIZE)
        return output
