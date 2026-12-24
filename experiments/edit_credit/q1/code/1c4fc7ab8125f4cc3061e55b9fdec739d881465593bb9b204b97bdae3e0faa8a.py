import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(x_ptr, out_ptr, K, BLOCK: tl.constexpr):
    idx = tl.program_id(0)
    base = x_ptr + idx * K
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, K, BLOCK):
        i = off + tl.arange(0, BLOCK)
        mask = i < K
        vals = tl.load(base + i, mask=mask, other=0.0)
        acc += vals
    mean = tl.sum(acc) / K
    result = (mean == float('-inf')).to(tl.int8)
    tl.store(out_ptr + idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        K = shape[1]
        out_shape = (shape[0], *shape[2:])
        out = torch.empty(out_shape, dtype=torch.int8, device=x.device)
        BLOCK = 1024
        grid = (out.numel(),)
        _mean_isneginf_kernel[grid](x, out, K, BLOCK=BLOCK)
        return out
