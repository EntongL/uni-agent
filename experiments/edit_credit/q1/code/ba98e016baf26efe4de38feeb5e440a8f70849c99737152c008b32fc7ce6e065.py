import torch
import triton
import triton.language as tl


@triton.jit
def _split_sub_kernel(x_ptr, out_ptr, M, N, split_size, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles one row (M dim) and tiles over N.
    row = pid
    if row >= M:
        return
    # x is [M, N]. split along dim=1 with split_size.
    # x_split[0] = x[:, 0:split_size], x_split[1] = x[:, split_size:2*split_size]
    # out = x_split[0] - x_split[1], shape [M, split_size]
    for start in range(0, split_size, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < split_size
        a = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
        b = tl.load(x_ptr + row * N + split_size + offs, mask=mask, other=0.0)
        tl.store(out_ptr + row * split_size + offs, a - b, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, split_size, num_splits):
        super(ModelNew, self).__init__()
        self.split_size = split_size
        self.num_splits = num_splits

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        out = torch.empty((M, self.split_size), dtype=x.dtype, device=x.device)
        BLOCK = 32
        grid = (M,)
        _split_sub_kernel[grid](x, out, M, N, self.split_size, BLOCK=BLOCK)
        return out
