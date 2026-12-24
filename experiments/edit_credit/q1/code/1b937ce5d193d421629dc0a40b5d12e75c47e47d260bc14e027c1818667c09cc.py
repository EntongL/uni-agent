import torch
import torch.nn as nn
import triton
import triton.language as tl

# Patch torch.cuda to work on NPU if CUDA is not available
if not torch.cuda.is_available():
    import torch.npu
    torch.cuda.is_available = lambda: True
    torch.cuda.current_device = lambda: torch.npu.current_device()
    torch.cuda.set_device = torch.npu.set_device
    torch.cuda.device = torch.npu.device
    torch.cuda.stream = torch.npu.stream
    _orig_cuda = torch.Tensor.cuda
    def _tensor_cuda(self, *args, **kwargs):
        return self.npu(*args, **kwargs)
    torch.Tensor.cuda = _tensor_cuda


@triton.jit
def _topk_nansum_kernel(x_ptr, out_ptr, N, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N

    # Maintain top-K values in a small register array
    # topk holds the K largest values seen so far (unsorted)
    topk = tl.full((K,), float('-inf'), dtype=tl.float32)

    for start in tl.range(0, N, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < N
        vals = tl.load(base + cols, mask=mask, other=float('-inf'))
        # Replace NaN with -inf
        vals = tl.where(vals != vals, float('-inf'), vals)

        # For each element in the block, try to insert into topk
        # We process the block by finding elements larger than the current min of topk
        min_topk = tl.min(topk)
        # Find all elements in this block that are > min_topk
        # We need to keep only the largest (K - count_of_existing) of them
        # Simplified: for each position, check if it beats the current min
        # Since K is small, we do K iterations of "find max of remaining, insert if > min"
        # But that's O(BLOCK*K) per block which is expensive.
        # Alternative: just find the max of the block, insert it, repeat K times
        # This gives us at most K new candidates per block, which is enough.
        block_vals = vals
        for _ in tl.range(0, K):
            m = tl.max(block_vals)
            if m > min_topk:
                # Replace the min in topk with m
                topk = tl.where(topk == min_topk, m, topk)
                min_topk = tl.min(topk)
            # Remove this max from block_vals (first occurrence)
            is_max = (block_vals == m)
            cumcount = tl.cumsum(is_max.to(tl.int32), axis=0)
            first_max = is_max & (cumcount == 1)
            block_vals = tl.where(first_max, float('-inf'), block_vals)

    total = tl.sum(topk)
    tl.store(out_ptr + row, total)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super(ModelNew, self).__init__()
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
        N = x.shape[1] * x.shape[2]
        grid = (x.shape[0],)
        _topk_nansum_kernel[grid](x, out, N, self.k, BLOCK=1024)
        return out


batch_size, width, height = 64, 128, 128
k = 16


def get_inputs():
    x = torch.randn(batch_size, width, height).npu()
    x[torch.rand(x.size()) > 0.99] = float("nan")
    return [x]


def get_init_inputs():
    return [height * width, k]
