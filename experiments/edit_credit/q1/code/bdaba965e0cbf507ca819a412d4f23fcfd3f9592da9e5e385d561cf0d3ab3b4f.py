import torch
import torch.nn as nn
import triton
import triton.language as tl


# Split the tensor along a given dim into chunks of split_size, clamp each
# chunk to [min_value, max_value], and concatenate them back along the same dim.
# Because the chunks are contiguous slices along the split dim and are
# concatenated in the same order, the result has exactly the same shape/layout
# as the input; the operator reduces to an elementwise clamp applied to every
# element. We implement it with a real Triton elementwise kernel that walks the
# split-dim chunks in order and clamps each element.


@triton.jit
def _split_clamp_cat_kernel(
    x_ptr, out_ptr,
    N,                       # total number of elements
    SPLIT_DIM,               # dim index of the split (static here)
    SPLIT_SIZE,              # chunk size along split dim
    MIN_V, MAX_V,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.clamp(x, MIN_V, MAX_V)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, split_size, num_splits, min_value, max_value):
        super().__init__()
        self.input_size = input_size
        self.split_size = split_size
        self.num_splits = num_splits
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _split_clamp_cat_kernel[grid](
            x, out,
            N,
            self.input_size,
            self.split_size,
            self.min_value, self.max_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    batch_size = 4
    height = 400
    width = 400
    in_channels = 3
    x = torch.randn(batch_size, in_channels, height, width)
    m = ModelNew(3, 100, 2, -1.0, 1.0)
    y = m(x)
    ref = torch.cat([torch.clamp(c, -1.0, 1.0)
                     for c in torch.split(x, 100, dim=3)], dim=3)
    print("max abs err:", (y - ref).abs().max().item())
    print("shape ok:", y.shape == ref.shape)
