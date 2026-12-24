import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_max_kernel(x_ptr, out_ptr, in_features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * in_features
    acc = tl.full([1], float('-inf'), dtype=tl.float32)
    for off in range(0, in_features, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < in_features
        vals = tl.load(base + idx, mask=mask, other=float('-inf'))
        vals = tl.maximum(vals, 0.0)
        acc = tl.maximum(acc, tl.max(vals))
    tl.store(out_ptr + row, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0],), dtype=x.dtype, device=x.device)
        grid = (x.shape[0],)
        _relu_max_kernel[grid](x, out, self.in_features, BLOCK=1024)
        return out
