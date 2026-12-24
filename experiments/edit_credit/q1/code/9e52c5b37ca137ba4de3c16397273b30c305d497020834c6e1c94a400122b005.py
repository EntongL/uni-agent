import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_maximum_kernel(Xp, Yp, Op, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(Xp + offsets, mask=mask)
    y = tl.load(Yp + offsets, mask=mask)
    # numerically stable sigmoid
    y_neg = -y
    sig = tl.where(y_neg >= 0, 1.0 / (1.0 + tl.exp(y_neg)),
                   tl.exp(-y_neg) / (1.0 + tl.exp(-y_neg)))
    res = tl.maximum(x, sig)
    tl.store(Op + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        x_ = x.contiguous()
        y_ = y.contiguous()
        out_ = out.view(-1)
        n_elements = out_.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_maximum_kernel[grid](x_, y_, out_, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
