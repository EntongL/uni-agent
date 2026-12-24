import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kldiv_kernel(x_ptr, target_ptr, out_ptr, batch, num_classes):
    # Compute silu(x) and KLDivLoss with reduction="batchmean"
    # KLDivLoss: loss = (1/batch) * sum over all elements of target * (log(target) - x_silu)
    # Actually KLDivLoss: loss_i = target_i * (log(target_i) - input_i)
    # with reduction="batchmean": sum(loss) / batch_size
    total = tl.zeros([1], dtype=tl.float32)
    for i in range(0, batch):
        row_off = i * num_classes
        for j in range(0, num_classes):
            x_val = tl.load(x_ptr + row_off + j)
            t_val = tl.load(target_ptr + row_off + j)
            # SiLU: x * sigmoid(x)
            x_silu = x_val * tl.sigmoid(x_val)
            # KLDivLoss element: target * (log(target) - x_silu)
            # Guard log(0) -> -inf; but target from softmax so > 0
            log_t = tl.log(t_val)
            loss_elem = t_val * (log_t - x_silu)
            total += loss_elem
    # batchmean reduction: total / batch
    result = total / batch
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        batch_size, num_classes = x.shape
        out = torch.empty(1, dtype=x.dtype, device=x.device)
        _silu_kldiv_kernel[(1,)](
            x, target, out, batch_size, num_classes
        )
        return out[0]
