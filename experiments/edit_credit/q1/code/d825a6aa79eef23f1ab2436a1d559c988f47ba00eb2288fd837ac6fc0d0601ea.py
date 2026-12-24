import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_one_hot_kernel(X, Out, NUM_CLASSES: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, NUM_CLASSES)
    vals = tl.load(X + row * NUM_CLASSES + offs)
    # log1p is monotonic, so argmax(log1p(v)) == argmax(v)
    idx = tl.argmax(vals, axis=0)
    out = (offs == idx).to(Out.dtype.element_ty)
    tl.store(Out + row * NUM_CLASSES + offs, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch, num_classes = x.shape
        _log1p_one_hot_kernel[(batch,)](
            x, out, NUM_CLASSES=num_classes
        )
        return out
