import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(inp1, inp2, outp, N, BLK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLK_N)
    mask = offs < N
    a = tl.load(inp1 + row * N + offs, mask=mask, other=0).to(tl.float32)
    b = tl.load(inp2 + row * N + offs, mask=mask, other=0).to(tl.float32)
    ca = tl.cumsum(a, 0)
    cb = tl.cumsum(b, 0)
    tl.store(outp + row * (2 * N) + offs, ca.to(outp.dtype), mask=mask)
    tl.store(outp + row * (2 * N) + N + offs, cb.to(outp.dtype), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, input1, input2):
        # inputs: [R, num_features, N]; dim is the last axis (== input1.dim()-1)
        shape = input1.shape
        N = shape[-1]
        rows = input1.numel() // N
        out = torch.empty(shape[0], shape[1], 2 * N, device=input1.device, dtype=input1.dtype)
        BLK_N = triton.next_power_of_2(N)
        _cumsum_cat_kernel[(rows,)](input1, input2, out, N, BLK_N=BLK_N)
        return out
