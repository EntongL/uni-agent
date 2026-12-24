import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, total_outputs, CHANNEL_SIZE: tl.constexpr):
    # x is pre-permuted to shape [dim0, dim2, dim3, CHANNEL_SIZE] (contiguous)
    # so each output element has CHANNEL_SIZE contiguous values
    # out shape: [dim0, dim2, dim3] (will be reshaped to [dim0, 1, dim2, dim3])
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
        # x shape: [64, 128, 512, 1024]
        # Permute to [64, 512, 1024, 128] so channel dim is last and contiguous
        x_permuted = x.permute(0, 2, 3, 1).contiguous()
        dim0, dim1, dim2, dim3 = x.shape
        total_outputs = dim0 * dim2 * dim3
        out_flat = torch.empty((total_outputs,), dtype=x.dtype, device=x.device)
        _max_log2_kernel[(256,)](x_permuted, out_flat, total_outputs, CHANNEL_SIZE=128)
        # Reshape to [dim0, 1, dim2, dim3]
        out = out_flat.reshape(dim0, 1, dim2, dim3)
        return out
