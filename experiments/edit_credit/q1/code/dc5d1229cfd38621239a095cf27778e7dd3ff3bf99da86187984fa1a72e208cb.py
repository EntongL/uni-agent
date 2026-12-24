import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr, total_elements, BLOCK: tl.constexpr):
    # x shape: (64, 128, 512, 1024), reduce max over dim=1 (size 128)
    # result shape: (64, 1, 512, 1024)
    # x is contiguous: index = (((a * 128) + b) * 512 + c) * 1024 + d
    # out index = ((a * 512) + c) * 1024 + d
    # total output elements = 64 * 512 * 1024 = 33554432
    pid = tl.program_id(0)
    # Each program handles a chunk of output elements
    # output element index -> (a, c, d)
    # out_idx = (a * 512 + c) * 1024 + d
    # For a given out_idx: a = out_idx // (512*1024), rem = out_idx % (512*1024), c = rem // 1024, d = rem % 1024
    # x index for (a, b, c, d) = ((a * 128 + b) * 512 + c) * 1024 + d
    #   = a * 128 * 512 * 1024 + b * 512 * 1024 + c * 1024 + d
    # So for fixed (a, c, d), varying b: x_idx = base + b * 524288
    # where base = a * 67108864 + c * 1024 + d

    # Process output elements in blocks
    # Total output = 33554432 elements
    # Use a loop over output elements
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, total_elements, num_progs * BLOCK):
        out_idx = offset  # linear index into output
        a = out_idx // 524288  # 512 * 1024
        rem = out_idx % 524288
        c = rem // 1024
        d = rem % 1024
        # base x index for b=0
        base = a * 67108864 + c * 1024 + d  # 128 * 512 * 1024 = 67108864
        # Load 128 values along dim=1
        b_offsets = tl.arange(0, 128)
        x_vals = tl.load(x_ptr + base + b_offsets * 524288)
        max_val = tl.max(x_vals)
        # sigmoid
        result = tl.sigmoid(max_val)
        tl.store(out_ptr + out_idx, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # output shape: (64, 1, 512, 1024)
        out = torch.empty((shape[0], 1, shape[2], shape[3]), dtype=x.dtype, device=x.device)
        total_elements = shape[0] * shape[2] * shape[3]
        BLOCK = 256
        grid = (256,)
        _max_sigmoid_kernel[grid](x, out, total_elements, BLOCK=BLOCK)
        return out
