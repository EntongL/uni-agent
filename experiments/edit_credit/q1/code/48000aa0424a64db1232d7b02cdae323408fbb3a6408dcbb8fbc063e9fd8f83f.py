import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, total_outputs):
    # Fixed grid of 256 programs, loop with tl.num_programs(0)
    # x shape: [64, 128, 512, 1024], reduce along dim=1 (size 128)
    # output shape: [64, 1, 512, 1024]
    # total_outputs = 64 * 512 * 1024 = 33554432
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # Each program handles multiple output elements
    # For each output element, we load 128 values and compute max then log2
    for idx in range(pid, total_outputs, num_progs):
        # idx maps to (i0, i2, i3)
        i3 = idx % 1024
        i2 = (idx // 1024) % 512
        i0 = idx // (1024 * 512)
        offsets = tl.arange(0, 128)
        # x index: i0 * 128 * 512 * 1024 + i1 * 512 * 1024 + i2 * 1024 + i3
        x_idx = i0 * 128 * 512 * 1024 + offsets * 512 * 1024 + i2 * 1024 + i3
        vals = tl.load(x_ptr + x_idx)
        result = tl.log2(tl.max(vals, axis=0))
        # out index: i0 * 512 * 1024 + i2 * 1024 + i3
        out_idx = i0 * 512 * 1024 + i2 * 1024 + i3
        tl.store(out_ptr + out_idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty((x.shape[0], 1, x.shape[2], x.shape[3]), device=x.device, dtype=x.dtype)
        total_outputs = x.shape[0] * x.shape[2] * x.shape[3]
        grid = (256,)
        _max_log2_kernel.grid(grid)(x, out, total_outputs)
        return out
