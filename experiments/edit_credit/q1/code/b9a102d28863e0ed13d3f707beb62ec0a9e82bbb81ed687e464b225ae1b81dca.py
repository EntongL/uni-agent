import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, channel_size, total_outputs):
    # Fixed grid of 256 programs, each loops over its assigned output elements
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # Each output element corresponds to one channel slice of size channel_size
    # We process one output element per iteration
    for idx in range(pid, total_outputs, num_progs):
        offs = tl.arange(0, 2048)
        mask = offs < channel_size
        vals = tl.load(x_ptr + idx * channel_size + offs, mask=mask, other=float('-inf'))
        result = tl.log2(tl.max(vals, axis=0))
        tl.store(out_ptr + idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        channel_size = shape[1]
        total_outputs = shape[0] * shape[2] * shape[3]
        out = torch.empty((shape[0], 1, shape[2], shape[3]), dtype=x.dtype, device=x.device)
        _max_log2_kernel[(256,)](x, out, channel_size, total_outputs)
        return out
