import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, total_outputs):
    # Fixed grid of 256 programs, each loops over its assigned output elements
    # channel_size is 128 (dim=1 of input [64, 128, 512, 1024])
    CHANNEL_SIZE = 128
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for idx in range(pid, total_outputs, num_progs):
        offs = tl.arange(0, CHANNEL_SIZE)
        vals = tl.load(x_ptr + idx * CHANNEL_SIZE + offs)
        result = tl.log2(tl.max(vals, axis=0))
        tl.store(out_ptr + idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        total_outputs = shape[0] * shape[2] * shape[3]
        out = torch.empty((shape[0], 1, shape[2], shape[3]), dtype=x.dtype, device=x.device)
        _max_log2_kernel[(256,)](x, out, total_outputs)
        return out
