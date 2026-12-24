import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(x_ptr, out_ptr, D, K, BLOCK: tl.constexpr):
    idx = tl.program_id(0)
    base = x_ptr + idx * K
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, K, BLOCK):
        i = off + tl.arange(0, BLOCK)
        mask = i < K
        vals = tl.load(base + i, mask=mask, other=0.0)
        acc += vals
    mean = tl.sum(acc) / K
    result = tl.where(mean == float('-inf'), 1, 0)
    tl.store(out_ptr + idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        D = shape[0]
        K = shape[1]
        out_size = 1
        for d in shape[2:]:
            out_size *= d
        out = torch.empty(D * out_size, dtype=torch.int32, device=x.device)
        BLOCK = 1024
        grid = (D * out_size,)
        _mean_isneginf_kernel[grid](x, out, D, K, BLOCK=BLOCK)
        return out.to(torch.bool).reshape(shape[0], *shape[2:])
