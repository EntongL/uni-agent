import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, num_rows, CHANNELS: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # Each program handles multiple rows in a loop
    for row in range(pid, num_rows, num_progs):
        cols = tl.arange(0, CHANNELS)
        vals = tl.load(x_ptr + row * CHANNELS + cols)
        m = tl.max(vals, axis=0)
        result = tl.log2(m)
        tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        # x shape: [64, 128, 512, 1024], max along dim=1 (128), keepdim
        # Result shape: [64, 1, 512, 1024]
        # Reshape to 2D: rows = 64*512*1024, cols = 128
        orig_shape = x.shape
        x_2d = x.permute(0, 2, 3, 1).reshape(-1, 128)
        num_rows = x_2d.shape[0]
        out = torch.empty((num_rows, 1), device=x.device, dtype=x.dtype)
        _max_log2_kernel[(256,)](x_2d, out, num_rows, CHANNELS=128)
        # Reshape back to [64, 1, 512, 1024]
        result = out.reshape(orig_shape[0], 1, orig_shape[2], orig_shape[3])
        return result
