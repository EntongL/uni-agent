import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_sum_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    eps,
    num_features,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * num_features
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < num_features
    x = tl.load(base + offs, mask=mask, other=0.0)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)

    mean = tl.sum(x, 0) / num_features
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / num_features
    rstd = 1.0 / tl.sqrt(var + eps)

    # normalized * w + b, then row sum
    y = xc * rstd * w + b
    s = tl.sum(tl.where(mask, y, 0.0), 0)
    tl.store(out_ptr + row, s)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_classes):
        super().__init__()
        self.num_features = num_features
        self.num_classes = num_classes
        # mirror reference parameters; LN default weight=1, bias=0
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.eps = 1e-5

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        NF = self.num_features
        out = torch.empty((B,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(NF)
        _ln_sum_kernel[(B,)](
            x, self.weight, self.bias, out,
            self.eps, NF,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
