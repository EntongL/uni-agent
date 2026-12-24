import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_bias_kernel(
    x_ptr, out_ptr, bias_ptr,
    total_elems, out_dim,
    BLOCK: tl.constexpr,
):
    # pid0: batch index, pid1: feature index
    batch = tl.program_id(0)
    feat = tl.program_id(1)

    # Each (batch, feat) slice has height*width elements
    slice_size = total_elems // (out_dim * tl.num_programs(1))
    base = x_ptr + (batch * tl.num_programs(1) + feat) * slice_size

    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, slice_size, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        vals = tl.load(base + idx)
        acc += tl.math.tanh(vals.to(tl.float32))
    total = tl.sum(acc)

    # Only one program per batch writes the output
    # Use atomic add to accumulate across features
    tl.atomic_add(out_ptr + batch, total)

    # Add bias in a separate step (done in forward)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.height = 32
        self.width = 32
        self.bias = nn.Parameter(torch.randn(tuple(bias_shape)))

    def forward(self, x):
        batch_size = x.shape[0]
        out = torch.zeros((batch_size, 1), device=x.device, dtype=torch.float32)
        total_elems = x.numel()
        grid = (batch_size, self.in_features)
        _tanh_sum_bias_kernel[grid](
            x, out, self.bias,
            total_elems, batch_size,
            BLOCK=4096,
        )
        out += self.bias
        return out
