import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_softmax_kernel(x_ptr, out_ptr,
                            batch_size, num_features,
                            BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    x_base = x_ptr + row * num_features
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < num_features
    x = tl.load(x_base + offs, mask=mask)
    # sigmoid
    s = tl.sigmoid(x)
    # softmax along dim=1
    m = tl.max(s, 0)
    e = tl.exp(s - m)
    denom = tl.sum(e, 0)
    y = e / denom
    tl.store(out_ptr + row * num_features + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, num_features = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(num_features)
        _sigmoid_softmax_kernel[(batch_size,)](x, out, batch_size, num_features,
                                               BLOCK_SIZE=BLOCK_SIZE)
        return out
