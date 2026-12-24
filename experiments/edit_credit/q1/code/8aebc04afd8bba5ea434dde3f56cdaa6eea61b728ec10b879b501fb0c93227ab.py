import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_gather_kernel(x, indices, out,
                           batch_size, num_classes, data_dim,
                           BLOCK_CLASS: tl.constexpr):
    b = tl.program_id(0)
    d = tl.program_id(1)

    # load x[b, :, d] - num_classes values
    class_offsets = tl.arange(0, BLOCK_CLASS)
    mask_c = class_offsets < num_classes
    x_vals = tl.load(x + (b * num_classes + class_offsets) * data_dim + d,
                     mask=mask_c)

    # softmax over num_classes
    x_max = tl.max(x_vals, 0)
    exp_vals = tl.exp(x_vals - x_max)
    sum_exp = tl.sum(exp_vals, 0)
    softmax_val_all = exp_vals / sum_exp

    # index for this (b, d)
    idx = tl.load(indices + (b * data_dim + d))
    # gather: sum softmax_val_all where class_offsets == idx
    gathered = tl.sum(tl.where(class_offsets == idx, softmax_val_all, 0.0), 0)

    out_offset = (b * data_dim + d)
    tl.store(out + out_offset, gathered)


class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        batch_size, num_classes, data_dim = x.shape
        out = torch.empty((batch_size, 1, data_dim), device=x.device, dtype=x.dtype)

        BLOCK_CLASS = triton.next_power_of_2(num_classes)
        _softmax_gather_kernel[(batch_size, data_dim)](
            x, indices, out,
            batch_size, num_classes, data_dim,
            BLOCK_CLASS=BLOCK_CLASS,
        )
        return out
