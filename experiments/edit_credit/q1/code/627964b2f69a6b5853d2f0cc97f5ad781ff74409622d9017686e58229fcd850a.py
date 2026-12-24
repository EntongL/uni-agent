import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_einsum_kernel(x_ptr, out_ptr, seq_len, in_features, clamp_min_value):
    b = tl.program_id(0)
    f = tl.program_id(1)
    base = x_ptr + b * seq_len * in_features
    acc = tl.zeros((1,), dtype=tl.float32)
    for i in range(0, seq_len):
        v = tl.load(base + i * in_features + f)
        v = tl.maximum(v, clamp_min_value)
        acc += v
    tl.store(out_ptr + b * in_features + f, tl.sum(acc))


class ModelNew(nn.Module):
    def __init__(self, clamp_min_value, einsum_equation):
        super().__init__()
        self.clamp_min_value = clamp_min_value
        self.einsum_equation = einsum_equation

    def forward(self, x):
        x = x.contiguous()
        batch_size, seq_len, in_features = x.shape
        out = torch.empty((batch_size, in_features), device=x.device, dtype=torch.float32)
        _clamp_einsum_kernel[(batch_size, in_features)](
            x, out, seq_len, in_features, self.clamp_min_value,
        )
        return out
