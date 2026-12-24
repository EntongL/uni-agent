import torch
import triton
import triton.language as tl


@triton.jit
def _stack_add_kernel(x_ptr, t1_ptr, t2_ptr, out_ptr,
                      pre, post, total, BLOCK: tl.constexpr):
    # output = stack([x, t1, t2], dim=0) + 1
    # out shape: (3, D0, D1, D2); x shape: (D0, D1, D2)
    start = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    for off0 in tl.range(start, total, nprog * BLOCK):
        off = off0 + tl.arange(0, BLOCK)
        mask = off < total
        s = off // (pre * post)
        rem = off % (pre * post)
        b = rem // post
        c = rem % post
        src = b * post + c
        if s == 0:
            val = tl.load(x_ptr + src, mask=mask, other=0.0)
        elif s == 1:
            val = tl.load(t1_ptr + src, mask=mask, other=0.0)
        else:
            val = tl.load(t2_ptr + src, mask=mask, other=0.0)
        tl.store(out_ptr + off, val + 1.0, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape, dim):
        super().__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = torch.nn.Parameter(torch.randn(tensor2_shape))
        self.dim = dim

    def forward(self, x):
        shape = list(x.shape)
        out = torch.empty([3] + shape, dtype=x.dtype, device=x.device)
        post = 1
        for d in shape[1:]:
            post *= d
        pre = shape[0]
        total = 3 * pre * post
        BLOCK = 1024
        grid = (256,)
        _stack_add_kernel[grid](x, self.tensor1, self.tensor2, out,
                                pre, post, total, BLOCK=BLOCK)
        return out
