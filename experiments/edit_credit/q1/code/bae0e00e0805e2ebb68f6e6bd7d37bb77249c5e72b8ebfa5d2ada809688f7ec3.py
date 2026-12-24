import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(x_ptr, out_ptr, outer, dim1, inner, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # x shape: (outer, dim1, inner); reduce over dim1 -> (outer, inner)
    idx = pid  # index into (outer, inner) flattened
    o = idx // inner
    c = idx % inner
    base = (o * dim1) * inner + c
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(0, dim1, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < dim1
        vals = tl.load(x_ptr + (base + offs * inner), mask=mask, other=0.0)
        acc += vals
    mean = tl.sum(acc) / dim1
    result = mean < float('-inf')
    tl.store(out_ptr + idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # x is (N, dim1, H, W); reduce over dim1
        N = shape[0]
        dim1 = shape[1]
        inner = shape[2] * shape[3]
        out = torch.empty((N, inner), dtype=torch.bool, device=x.device)
        BLOCK = 32
        grid = (N * inner,)
        _mean_isneginf_kernel[grid](x, out, N, dim1, inner, BLOCK=BLOCK)
        return out.reshape(shape[0], shape[2], shape[3])
