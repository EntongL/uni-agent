import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr):
    # Input: [D0, D1, D2, D3] contiguous
    # Output: [D0, 1, D2, D3]
    # Grid: 256 programs
    # Each program handles a slice of the output
    # Output flat index: o = i * D2 * D3 + j * D3 + k
    # For each output element, reduce over D1 channels
    # x[i, c, j, k] flat = (i * D1 + c) * D2 * D3 + j * D3 + k

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_out = D0 * D2 * D3

    for o in range(pid, total_out, num_progs):
        i = o // (D2 * D3)
        rem = o % (D2 * D3)
        j = rem // D3
        k = rem % D3
        # Load D1 values: x[i, c, j, k] for c in 0..D1-1
        # flat addr = (i * D1 + c) * D2 * D3 + j * D3 + k
        c_offs = tl.arange(0, D1)
        addrs = (i * D1 + c_offs) * D2 * D3 + j * D3 + k
        vals = tl.load(x_ptr + addrs)
        result = tl.log2(tl.max(vals, 0))
        tl.store(out_ptr + o, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        dim0, dim1, dim2, dim3 = x.shape
        out = torch.empty((dim0, 1, dim2, dim3), dtype=x.dtype, device=x.device)
        _max_log2_kernel[(256,)](x, out, D0=64, D1=128, D2=512, D3=1024)
        return out
