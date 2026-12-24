import torch
import triton
import triton.language as tl


@triton.jit
def _neg_isnan_kernel(X, Out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    negx = -x
    isnan_res = (negx != negx)
    tl.store(Out + offs, isnan_res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        n = x_flat.numel()
        out = torch.empty_like(x_flat, dtype=torch.bool)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _neg_isnan_kernel[grid](x_flat, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
