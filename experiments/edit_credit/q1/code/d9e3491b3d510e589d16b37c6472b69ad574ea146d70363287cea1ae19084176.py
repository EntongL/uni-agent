import torch
import triton
import triton.language as tl


@triton.jit
def _neg_isnan_kernel(X, OUT, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements
    x = tl.load(X + offs, mask=mask)
    xn = -x
    is_nan = (xn != xn).to(tl.int8)
    tl.store(OUT + offs, is_nan, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        total_elements = x_flat.numel()
        out = torch.empty(total_elements, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        num_blocks = triton.cdiv(total_elements, BLOCK_SIZE)
        _neg_isnan_kernel[(num_blocks,)](x_flat, out, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
