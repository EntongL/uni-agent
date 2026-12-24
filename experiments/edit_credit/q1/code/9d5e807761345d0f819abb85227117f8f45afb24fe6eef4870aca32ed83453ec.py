import torch
import triton
import triton.language as tl


@triton.jit
def _std_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    count = 0
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(base + idx, mask=mask, other=0.0)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)
        count += BLOCK
    mean = total / N
    var = total_sq / N - mean * mean
    std = tl.sqrt(tl.maximum(var, 0.0))
    tl.store(out_ptr + row, std)


@triton.jit
def _addcmul_kernel(x_ptr, std_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    std_val = tl.load(std_ptr + row)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(base + idx, mask=mask, other=0.0)
        result = std_val * std_val + vals
        tl.store(out_ptr + row * N + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # x is (batch_size, input_size, height, width)
        # std over dim=1, keepdim=True -> (batch_size, 1, height, width)
        batch_size = shape[0]
        input_size = shape[1]
        hw = shape[2] * shape[3]
        # Reshape to (batch_size * hw, input_size) for reduction over input_size
        # Actually std is over dim=1 which is input_size=3
        # x[b, i, h, w] -> for each (b, h, w), compute std over i
        # Reshape to (batch_size * height * width, input_size)
        x_2d = x.reshape(batch_size * hw, input_size)
        std_out = torch.empty(batch_size * hw, device=x.device, dtype=torch.float32)
        out = torch.empty_like(x)
        out_2d = out.reshape(batch_size * hw, input_size)

        _std_kernel[(batch_size * hw,)](x_2d, std_out, input_size, BLOCK=input_size)
        _addcmul_kernel[(batch_size * hw,)](x_2d, std_out, out_2d, input_size, BLOCK=input_size)

        return out.reshape(shape)
