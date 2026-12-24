import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(
    x1_ptr,
    x2_ptr,
    out_ptr,
    D,
    D2,
    BLOCK_D: tl.constexpr,
):
    """Per (row, feature) contiguous row (the reduction `dim` axis):

        out[..., 0 : D]  = cumsum(x1, dim)
        out[..., D : 2D] = cumsum(x2, dim) + cumsum(x1, dim).sum()   # cat continues x1 total

    so that out == torch.cat((cumsum(x1, dim), cumsum(x2, dim)), dim).
    """
    pid = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    base = pid * D + d

    # x1: compute inclusive cumsum and its total in one pass.
    v1 = tl.load(x1_ptr + base)
    s1 = tl.cumsum(v1)
    total1 = tl.sum(v1)
    tl.store(out_ptr + base, s1)

    # x2: cumsum plus the running offset (x1 total) so the cat block continues.
    v2 = tl.load(x2_ptr + base)
    s2 = tl.cumsum(v2) + total1
    tl.store(out_ptr + pid * D2 + d, s2)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, input1, input2):
        x1 = input1.contiguous()
        x2 = input2.contiguous()
        shape = list(x1.shape)
        D = shape[self.dim]
        D2 = 2 * D
        R = 1
        for i in range(len(shape)):
            if i != self.dim:
                R *= shape[i]

        out_shape = shape[:self.dim] + [D2] + shape[self.dim + 1:]
        output = torch.empty(out_shape, dtype=x1.dtype, device=x1.device)

        BLOCK_D = triton.next_power_of_2(D)
        _cumsum_cat_kernel[(R,)](
            x1, x2, output,
            D, D2,
            BLOCK_D=BLOCK_D,
        )
        return output
