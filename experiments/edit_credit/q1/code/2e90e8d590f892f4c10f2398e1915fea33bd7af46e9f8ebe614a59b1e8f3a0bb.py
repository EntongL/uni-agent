import torch
import triton
import triton.language as tl


@triton.jit
def _split_sub_kernel(x_ptr, out_ptr, total, N, K, split_size, BLOCK: tl.constexpr):
    # x is [M, N, K]. Split along dim=1 (size N) into chunks of split_size.
    # x_split[0] = x[:, 0:split_size, :], x_split[1] = x[:, split_size:2*split_size, :]
    # out = x_split[0] - x_split[1], shape [M, split_size, K], flattened to total.
    pid = tl.program_id(0)
    stride = tl.num_programs(0) * BLOCK
    start = pid * BLOCK
    for base in range(start, total, stride):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        # out index -> (m, s, k)
        k = offs % K
        s = (offs // K) % split_size
        m = offs // (K * split_size)
        a = tl.load(x_ptr + (m * N + s) * K + k, mask=mask, other=0.0)
        b = tl.load(x_ptr + (m * N + split_size + s) * K + k, mask=mask, other=0.0)
        tl.store(out_ptr + offs, a - b, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, split_size, num_splits):
        super(ModelNew, self).__init__()
        self.split_size = split_size
        self.num_splits = num_splits

    def forward(self, x):
        x = x.contiguous()
        M, N, K = x.shape[0], x.shape[1], x.shape[2]
        total = M * self.split_size * K
        out = torch.empty((total,), dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = (256,)
        _split_sub_kernel[grid](x, out, total, N, K, self.split_size, BLOCK=BLOCK)
        return out
