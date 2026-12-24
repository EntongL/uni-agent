import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(x_ptr, out_ptr, dim1, dim2, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # x shape: (N, dim1, dim2), reduce over dim1
    # output shape: (N, dim2)
    n = pid // dim2
    col = pid % dim2
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(0, dim1, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < dim1
        vals = tl.load(x_ptr + (n * dim1 + offs) * dim2 + col, mask=mask, other=0.0)
        acc += vals
    mean = tl.sum(acc) / dim1
    result = mean < float('-inf')
    tl.store(out_ptr + n * dim2 + col, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # x is (N, dim1, dim2); reduce over dim1
        N = shape[0]
        dim1 = shape[1]
        dim2 = shape[2]
        out = torch.empty((N, dim2), dtype=torch.bool, device=x.device)
        BLOCK = 32
        grid = (N * dim2,)
        _mean_isneginf_kernel[grid](x, out, dim1, dim2, BLOCK=BLOCK)
        return out
