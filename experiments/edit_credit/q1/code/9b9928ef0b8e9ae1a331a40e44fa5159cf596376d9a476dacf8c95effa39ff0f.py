import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_min_kernel(x_ptr, w_ptr, out_ptr,
                       C, N, M,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (C * N * M)
    # x is contiguous (C, N, M); channel index = flat // (N*M)
    c = offs // (N * M)
    x = tl.load(x_ptr + offs, mask=mask)
    w = tl.load(w_ptr + c, mask=mask)
    prelu = tl.where(x > 0, x, w * x)
    res = tl.minimum(prelu, x)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, num_features):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        C = shape[0]
        N = shape[1]
        M = shape[2]
        out = torch.empty_like(x)
        total = C * N * M
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _prelu_min_kernel[grid](x, self.prelu.weight, out, C, N, M,
                                BLOCK_SIZE=BLOCK_SIZE)
        return out
