import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_glu_kernel(x_ptr, out_ptr, batch_size, half_features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    if row >= batch_size:
        return
    offs = col * BLOCK + tl.arange(0, BLOCK)
    mask = offs < half_features
    a = tl.load(x_ptr + row * (2 * half_features) + offs, mask=mask, other=0.0)
    b = tl.load(x_ptr + row * (2 * half_features) + half_features + offs, mask=mask, other=0.0)
    a_inf = (a == float('inf')) | (a == float('-inf'))
    b_inf = (b == float('inf')) | (b == float('-inf'))
    result = a_inf.to(tl.float32) * tl.sigmoid(b_inf.to(tl.float32))
    tl.store(out_ptr + row * half_features + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        half_features = self.input_features // 2
        out = torch.empty((batch_size, half_features), dtype=torch.float32, device=x.device)
        BLOCK = 64
        grid = (batch_size, (half_features + BLOCK - 1) // BLOCK)
        _isinf_glu_kernel[grid](x, out, batch_size, half_features, BLOCK=BLOCK)
        return out
