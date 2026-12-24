import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(X, Out, R, C, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < R
    x = tl.load(X + offs * C + offs, mask=mask)
    is_neg_inf = (x == float("-inf"))
    tl.store(Out + offs, is_neg_inf, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))
        self.R = tensor_shape[0]
        self.C = tensor_shape[1]

    def forward(self, x):
        R = x.shape[0]
        C = x.shape[1]
        out = torch.empty((R,), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 64
        grid = (triton.cdiv(R, BLOCK_SIZE),)
        _isneginf_diag_kernel[grid](x, out, R, C, BLOCK_SIZE=BLOCK_SIZE)
        return out
