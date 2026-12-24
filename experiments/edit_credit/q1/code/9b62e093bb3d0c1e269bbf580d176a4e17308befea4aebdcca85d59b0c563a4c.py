import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _test_kernel(out_ptr, n):
    row = tl.program_id(0)
    tl.store(out_ptr + row, 42.0)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        batch_size = x.shape[0]
        out = torch.empty(batch_size, dtype=torch.float32, device=x.device)
        grid = (batch_size,)
        _test_kernel[grid](out, batch_size)
        return out
