import torch
import triton
import triton.language as tl


@triton.jit
def _pool_square_kernel(x_ptr, out_ptr, NUM_ELEMS, C, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    batch_idx = pid // C
    chan_idx = pid % C
    base = x_ptr + (batch_idx * C + chan_idx) * NUM_ELEMS
    total = 0.0
    for i in range(0, NUM_ELEMS, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        vals = tl.load(base + offs)
        total += tl.sum(vals)
    mean_val = total / NUM_ELEMS
    out_ptr[pid] = mean_val * mean_val


class ModelNew(torch.nn.Module):
    def __init__(self, output_size):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty(B, C, 1, 1, device=x.device, dtype=x.dtype)
        grid = (B * C,)
        num_elems = H * W
        _pool_square_kernel[grid](x, out, num_elems, C, BLOCK=256)
        return out
