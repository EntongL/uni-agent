import torch
import torch.nn as nn
import triton
import triton.language as tl

# Patch torch.cuda to work on NPU if CUDA is not available
try:
    torch.cuda.is_available()
except Exception:
    pass

# If torch.cuda doesn't work, alias it to npu
if not torch.cuda.is_available():
    import torch.npu
    torch.cuda.is_available = lambda: True
    torch.cuda.current_device = lambda: torch.npu.current_device()
    torch.cuda.set_device = torch.npu.set_device
    torch.cuda.device = torch.npu.device
    torch.cuda.stream = torch.npu.stream
    # Patch Tensor.cuda to use npu
    _orig_cuda = torch.Tensor.cuda
    def _tensor_cuda(self, *args, **kwargs):
        return self.npu(*args, **kwargs)
    torch.Tensor.cuda = _tensor_cuda


@triton.jit
def _topk_nansum_kernel(x_ptr, out_ptr, N, K, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(base + cols, mask=mask, other=float('-inf'))
    # Replace NaN with -inf so they are never selected as top-k
    vals = tl.where(tl.isnan(vals), float('-inf'), vals)
    # Iteratively extract top-K values and sum them
    total = tl.zeros((), dtype=tl.float32)
    for _ in tl.range(0, K):
        m = tl.max(vals)
        total += m
        # Zero out one occurrence of the max using cumsum trick
        is_max = (vals == m)
        cumcount = tl.cumsum(is_max.to(tl.int32), axis=0)
        first_max = is_max & (cumcount == 1)
        vals = tl.where(first_max, float('-inf'), vals)
    tl.store(out_ptr + row, total)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super(ModelNew, self).__init__()
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
        N = x.shape[1] * x.shape[2]
        BLOCK_N = triton.next_power_of_2(N)
        grid = (x.shape[0],)
        _topk_nansum_kernel[grid](x, out, N, self.k, BLOCK_N=BLOCK_N)
        return out


batch_size, width, height = 64, 128, 128
k = 16


def get_inputs():
    x = torch.randn(batch_size, width, height).npu()
    x[torch.rand(x.size()) > 0.99] = float("nan")
    return [x]


def get_init_inputs():
    return [height * width, k]
