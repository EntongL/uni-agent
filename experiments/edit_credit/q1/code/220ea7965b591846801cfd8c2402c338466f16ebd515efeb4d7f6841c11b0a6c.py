import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(x_ptr, out_ptr, reduction_size, N, BLOCK_REDUCTION: tl.constexpr, BLOCK_N: tl.constexpr):
    # Each program handles one batch element (dim=0 index)
    b = tl.program_id(0)
    base = x_ptr + b * reduction_size * N

    # Compute std over dim=1 (reduction_size elements), each element has N values
    # std = sqrt(mean(x^2) - mean(x)^2)
    # We need to reduce over reduction_size * N elements
    total = tl.zeros((BLOCK_N,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK_N,), dtype=tl.float32)
    count = 0
    for r in range(0, reduction_size):
        for n_off in range(0, N, BLOCK_N):
            n_idx = n_off + tl.arange(0, BLOCK_N)
            mask = n_idx < N
            vals = tl.load(base + r * N + n_idx, mask=mask, other=0.0)
            total += tl.sum(vals)
            total_sq += tl.sum(vals * vals)
            count += BLOCK_N
    # count is reduction_size * N
    mean = total / (reduction_size * N)
    mean_sq = total_sq / (reduction_size * N)
    variance = mean_sq - mean * mean
    std_x = tl.sqrt(tl.maximum(variance, 0))
    std_scalar = tl.sum(std_x)  # scalar

    # result = std_x * std_x + x = variance + x  (addcmul with value=1)
    # Actually addcmul(std_x, std_x, x, value=1) = std_x + 1 * (std_x * x)
    # Wait: torch.addcmul(input, tensor1, tensor2, value) = input + value * (tensor1 * tensor2)
    # So result = std_x + 1 * (std_x * x) = std_x * (1 + x)
    # But std_x is shape (batch, 1, 1, 1) and x is (batch, input_size, height, width)
    # So result = std_x + std_x * x = std_x * (1 + x)
    for r in range(0, reduction_size):
        for n_off in range(0, N, BLOCK_N):
            n_idx = n_off + tl.arange(0, BLOCK_N)
            mask = n_idx < N
            vals = tl.load(base + r * N + n_idx, mask=mask, other=0.0)
            result = std_scalar + std_scalar * vals
            tl.store(out_ptr + b * reduction_size * N + r * N + n_idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        N = x.shape[2] * x.shape[3]  # height * width
        # Flatten dim 2 and 3 for simpler indexing
        x_flat = x.view(batch_size, self.input_size, N)
        out_flat = out.view(batch_size, self.input_size, N)

        BLOCK_REDUCTION = 1
        BLOCK_N = 256
        grid = (batch_size,)
        _std_addcmul_kernel[grid](
            x_flat, out_flat, self.reduction_size, N,
            BLOCK_REDUCTION=BLOCK_REDUCTION, BLOCK_N=BLOCK_N,
        )
        return out
