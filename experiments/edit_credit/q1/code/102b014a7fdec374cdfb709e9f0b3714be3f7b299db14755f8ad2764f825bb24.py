import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(x_ptr, out_ptr, total_rows, N, BLOCK: tl.constexpr):
    # x is [total_rows, N] where total_rows = batch_size * hw
    # Each row: compute std (Bessel-corrected, n-1) over N elements, then result = std^2 + x
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for row in range(pid, total_rows, num_progs):
        base = row * N
        _sum = tl.zeros((), dtype=tl.float32)
        _sumsq = tl.zeros((), dtype=tl.float32)
        for off in range(0, N, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < N
            vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
            _sum += tl.sum(vals)
            _sumsq += tl.sum(vals * vals)
        n = N
        # Bessel-corrected variance: var = (sumsq - n*mean^2) / (n-1)
        # Equivalent: var = (sumsq - sum^2/n) / (n-1)
        mean = _sum / n
        var = (_sumsq - n * mean * mean) / (n - 1)
        std_x = tl.sqrt(tl.maximum(var, 0.0))
        result_val = std_x * std_x
        for off in range(0, N, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < N
            vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
            tl.store(out_ptr + base + idx, result_val + vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        batch_size = shape[0]
        input_size = shape[1]
        hw = shape[2] * shape[3]
        total_rows = batch_size * hw
        x_2d = x.reshape(total_rows, input_size)
        out = torch.empty_like(x_2d)
        N = input_size
        BLOCK = max(N, 16)
        grid = (256,)
        _std_addcmul_kernel[grid](x_2d, out, total_rows, N, BLOCK=BLOCK)
        return out.reshape(shape)
