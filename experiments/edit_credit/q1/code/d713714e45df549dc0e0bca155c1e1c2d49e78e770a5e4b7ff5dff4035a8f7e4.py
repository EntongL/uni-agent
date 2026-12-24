import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(x_ptr, out_ptr, N, C, H, W, block_size: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    # Sum over the spatial dims (H*W) for this (n, c)
    total_elements = H * W
    acc = tl.zeros((1,), dtype=tl.float32)
    for start in range(0, total_elements, block_size):
        idx = start + tl.arange(0, block_size)
        mask = idx < total_elements
        vals = tl.load(x_ptr + (n * C + c) * total_elements + idx, mask=mask, other=0.0)
        acc += tl.sum(vals)
    mean = acc / total_elements
    tl.store(out_ptr + n * C + c, mean < float('-inf'))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, C), dtype=torch.bool, device=x.device)
        block_size = 128
        grid = (N, C)
        _mean_isneginf_kernel[grid](x, out, N, C, H, W, block_size=block_size)
        return out
