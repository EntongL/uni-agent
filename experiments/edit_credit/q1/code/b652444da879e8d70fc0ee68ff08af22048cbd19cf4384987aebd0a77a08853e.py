import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_one_hot_kernel(X, Out, NUM_CLASSES: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, NUM_CLASSES)
    x = tl.load(X + row * NUM_CLASSES + cols)
    v = tl.log1p(x)
    idx = tl.argmax(v, axis=0)
    out = (cols == idx).to(tl.float32)
    tl.store(Out + row * NUM_CLASSES + cols, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size, num_classes = x.shape
        out = torch.empty_like(x)
        _log1p_one_hot_kernel[(batch_size,)](
            x, out, NUM_CLASSES=num_classes
        )
        return out
