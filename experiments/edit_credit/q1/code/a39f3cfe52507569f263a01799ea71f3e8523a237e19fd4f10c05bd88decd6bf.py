import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_self_fwd_kernel(X, Out, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x = tl.load(X + block_index, mask=block_mask)
    s = tl.sigmoid(x)
    # F.kl_div(input=s, target=s, log_target=False) => target * (log(target) - input) = s * (log(s) - s)
    y = s * (tl.log(s) - s)
    tl.store(Out + block_index, y, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, reduction="none"):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.reduction = reduction

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _kl_self_fwd_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
