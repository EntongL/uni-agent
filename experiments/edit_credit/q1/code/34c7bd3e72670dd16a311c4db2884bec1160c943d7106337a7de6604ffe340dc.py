import torch
import triton
import triton.language as tl


@triton.jit
def _min_or_kernel(X1, X2, O1, O2, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    a = tl.load(X1 + offsets, mask=mask)
    b = tl.load(X2 + offsets, mask=mask)
    mn = tl.minimum(a, b)
    lor = (a > 0.5) | (b > 0.5)
    tl.store(O1 + offsets, mn, mask=mask)
    tl.store(O2 + offsets, lor, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2):
        in1 = input1.contiguous()
        in2 = input2.contiguous()
        shape = in1.shape
        n_elements = in1.numel()
        out1 = torch.empty_like(in1)
        out2 = torch.empty(shape, device=in1.device, dtype=torch.bool)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _min_or_kernel[grid](in1, in2, out1, out2, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        return out1, out2


if __name__ == "__main__":
    t1 = torch.randn(10, 10)
    t2 = torch.randn(10, 10)
    m = ModelNew()
    o1, o2 = m(t1, t2)
    print(o1.shape, o2.shape)
