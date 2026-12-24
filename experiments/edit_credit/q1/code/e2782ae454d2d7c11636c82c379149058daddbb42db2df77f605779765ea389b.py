import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_prelu_kernel(
    X, W, OUT,
    total_elements,
    HW,          # H * W (spatial block size per channel-plane element group)
    C,           # num channels (dim 1)
    BLOCK_SIZE: tl.constexpr,
):
    block_start = tl.program_id(0) * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements
    xv = tl.load(X + offs, mask=mask)
    # channel index for a contiguous element e: c = (e // HW) % C
    c_idx = (offs // HW) % C
    wv = tl.load(W + c_idx, mask=mask)
    res = tl.where(xv > 0, xv, wv * xv)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, slope):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=slope)
        self.num_parameters = num_parameters

    def forward(self, x):
        out = torch.empty_like(x)
        # x shape: (N, C, H, W), weight broadcasts over channel dim (dim 1)
        shape = x.shape
        if x.dim() >= 2:
            C = shape[1]
            HW = 1
            for d in shape[2:]:
                HW = HW * d
        else:
            C = self.num_parameters
            HW = 1
        total = x.numel()
        weight = self.prelu.weight.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _where_prelu_kernel[grid](x, weight, out, total, HW, C, BLOCK_SIZE=BLOCK_SIZE)
        return out
