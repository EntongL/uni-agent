import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x is [batch, N] logically (input_size * height * width per batch row)
    # Each program handles one batch row: compute std over dim, then result
    row = tl.program_id(0)
    base = row * N
    # Compute sum and sum of squares for std (population std, like torch.std default)
    _sum = tl.zeros((), dtype=tl.float32)
    _sumsq = tl.zeros((), dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        _sum += tl.sum(vals)
        _sumsq += tl.sum(vals * vals)
    n = N
    mean = _sum / n
    var = _sumsq / n - mean * mean
    std_x = tl.sqrt(tl.maximum(var, 0.0))
    # result = std_x * std_x + x  (addcmul(std_x, std_x, x, value=1) = std_x*std_x + 1*x)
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
        # x is [batch_size, input_size, height, width]
        # std over dim=1 (input_size), keepdim=True
        # Result: addcmul(std_x, std_x, x, value=1) = std_x^2 + x
        # std_x is [batch, 1, height, width], broadcast over input_size dim
        batch_size = shape[0]
        input_size = shape[1]
        hw = shape[2] * shape[3]
        # For each batch and each (h,w) position, compute std over input_size dim
        # Reshape to [batch * hw, input_size] for the kernel
        # Actually, let's think differently:
        # x[b, i, h, w], std over i dim -> std_x[b, 1, h, w]
        # result[b, i, h, w] = std_x[b, 0, h, w]^2 + x[b, i, h, w]
        # So for each (b, h, w), we compute std over the input_size values, then add std^2 to each
        # Reshape x to [batch * hw, input_size]
        x_2d = x.reshape(batch_size * hw, input_size)
        out = torch.empty_like(x_2d)
        N = input_size
        BLOCK = max(N, 16)
        grid = (batch_size * hw,)
        _std_addcmul_kernel[grid](x_2d, out, N, BLOCK=BLOCK)
        return out.reshape(shape)
