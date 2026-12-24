import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_eq_kernel(x_ptr, y_ptr, out_ptr, batch, width, height, BLOCK: tl.constexpr):
    # each program handles one (batch, width) row of length height
    pid = tl.program_id(0)
    row = pid  # pid in [0, batch*width)
    # load x row and y row
    offs = tl.arange(0, BLOCK)
    mask = offs < height
    x = tl.load(x_ptr + row * height + offs, mask=mask, other=float('-inf'))
    y = tl.load(y_ptr + row * height + offs, mask=mask, other=float('-inf'))
    # log_softmax along the row (dim=1 => height axis)
    x_max = tl.max(x, axis=0)
    y_max = tl.max(y, axis=0)
    x_exp = tl.exp(x - x_max)
    y_exp = tl.exp(y - y_max)
    x_logsumexp = x_max + tl.log(tl.sum(x_exp, axis=0))
    y_logsumexp = y_max + tl.log(tl.sum(y_exp, axis=0))
    x_ls = x - x_logsumexp
    y_ls = y - y_logsumexp
    eq = (x_ls == y_ls).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * height + offs, eq, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        batch, width, height = x.shape
        grid = (batch * width,)
        _logsoftmax_eq_kernel[grid](x, y, out, batch, width, height, BLOCK=height)
        return out
