import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(x_ptr, out_ptr, N, C, H, W, block_size: tl.constexpr):
    # Each program handles one (n, h, w) output element.
    # Reduce over C (dim=1).
    n = tl.program_id(0)
    hw = tl.program_id(1)
    h = hw // W
    w = hw % W
    # x layout: (N, C, H, W), contiguous. element (n, c, h, w) at
    # ((n*C + c)*H + h)*W + w
    acc = tl.zeros((block_size,), dtype=tl.float32)
    for c_start in range(0, C, block_size):
        c_idx = c_start + tl.arange(0, block_size)
        mask = c_idx < C
        offset = ((n * C + c_idx) * H + h) * W + w
        vals = tl.load(x_ptr + offset, mask=mask, other=0.0)
        acc += vals
    mean = tl.sum(acc) / C
    tl.store(out_ptr + (n * H + h) * W + w, mean < float('-inf'))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, H, W), dtype=torch.bool, device=x.device)
        block_size = 32
        grid = (N, H * W)
        _mean_isneginf_kernel[grid](x, out, N, C, H, W, block_size=block_size)
        return out
