import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_lt_kernel(X_IN, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_IN + offsets, mask=mask)
    # Reference: relu(x) then torch.lt(relu(x), 0.5).
    # true exactly when 0 <= relu(x) < 0.5, i.e. 0 <= x < 0.5.
    relu_x = tl.maximum(x, 0.0)
    res = (relu_x < 0.5)
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x_orig = x
        n_elements = x.numel()
        x_c = x.contiguous().view(-1)
        X_IN_f = x_c.to(torch.float32) if x_c.dtype != torch.float32 else x_c
        out_u8 = torch.empty(n_elements, dtype=torch.uint8, device=x.device)

        BLOCK_SIZE = 1024
        total_blocks = triton.cdiv(n_elements, BLOCK_SIZE)
        grid = (total_blocks,)
        _relu_lt_kernel[grid](X_IN_f, out_u8, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        out_bool = out_u8.to(torch.bool).view(x_orig.shape)
        return out_bool
