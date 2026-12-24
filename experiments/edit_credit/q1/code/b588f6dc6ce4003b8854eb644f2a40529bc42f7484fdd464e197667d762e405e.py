import torch
import triton
import triton.language as tl


@triton.jit
def _maximum_kernel(input1, input2, out, n_elements,
                    dim1, dim2, s1, s2, s3,
                    BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    flat = tl.where(mask, offs, 0)
    # shape is (s1, s2, s3); dim1 and dim2 are the two meshgrid dims
    idx2 = flat % s3
    tmp = flat // s3
    idx1 = tmp % s2
    idx0 = tmp // s2
    g1 = tl.where(idx1 == dim1, idx0, tl.where(idx2 == dim1, idx2, idx1))
    g2 = tl.where(idx1 == dim2, idx0, tl.where(idx2 == dim2, idx2, idx1))
    a = tl.load(input1 + flat, mask=mask, other=0.0)
    b = tl.load(input2 + flat, mask=mask, other=0.0)
    val = tl.maximum(a + g1, b + g2)
    tl.store(out + flat, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1: int, dim2: int):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(input1)
        shape = input1.shape
        n_elements = input1.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _maximum_kernel[grid](
            input1, input2, out, n_elements,
            self.dim1, self.dim2,
            shape[0], shape[1], shape[2],
            BLOCK=BLOCK,
        )
        return out
