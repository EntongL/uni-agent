import torch
import triton
import triton.language as tl


@triton.jit
def _maximum_kernel(
    in1_ptr, in2_ptr, out_ptr,
    n1, n2,
    dim1, dim2,
    numel,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    for start in range(pid * BLOCK, numel, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < numel

        # input shape: (N0, n1, n2)
        idx2 = tl.where(mask, offs % n2, 0)
        tmp = tl.where(mask, offs // n2, 0)
        idx1 = tl.where(mask, tmp % n1, 0)
        idx0 = tl.where(mask, tmp // n1, 0)
        flat = idx0 * n1 * n2 + idx1 * n2 + idx2

        a = tl.load(in1_ptr + flat, mask=mask, other=0.0)
        b = tl.load(in2_ptr + flat, mask=mask, other=0.0)

        g1 = tl.where(dim1 == 1, idx1.to(a.dtype), idx2.to(a.dtype))
        g2 = tl.where(dim1 == 1, idx2.to(a.dtype), idx1.to(a.dtype))

        res = tl.maximum(a + g1, b + g2)
        tl.store(out_ptr + flat, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1: int, dim2: int):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(input1)
        numel = input1.numel()
        n1 = input1.size(self.dim1)
        n2 = input1.size(self.dim2)
        BLOCK = 1024
        grid = (256,)
        _maximum_kernel[grid](
            input1, input2, out,
            n1, n2,
            self.dim1, self.dim2,
            numel,
            BLOCK=BLOCK,
        )
        return out
