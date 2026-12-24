import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_one_hot_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK
    offs = cols + tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    argmax = tl.argmax(vals, axis=0)
    out = (tl.arange(0, BLOCK) == argmax).to(Out.dtype.element_ty)
    tl.store(Out + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size, num_classes = x.shape
        out = torch.empty((batch_size, num_classes), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(num_classes)
        _log1p_one_hot_kernel[(batch_size, triton.cdiv(num_classes, BLOCK))](
            x, out, num_classes, BLOCK=BLOCK,
        )
        return out
