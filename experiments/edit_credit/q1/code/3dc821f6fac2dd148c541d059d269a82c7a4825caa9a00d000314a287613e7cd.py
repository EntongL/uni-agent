import torch
import triton
import triton.language as tl


@triton.jit
def _pow_logical_and_kernel(X, Y, O1, O2, n_elements, in_features,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs = pid * BLOCK_SIZE
    for _ in range(0, tl.cdiv(n_elements, BLOCK_SIZE * num_progs)):
        mask = offs < n_elements
        x = tl.load(X + offs, mask=mask)
        y = tl.load(Y + offs, mask=mask)

        cond = (x > 0) & (y < in_features)
        tl.store(O1 + offs, cond.to(tl.float32), mask=mask)

        out2 = x * x + y * y
        tl.store(O2 + offs, out2, mask=mask)

        offs += BLOCK_SIZE * num_progs


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        n_elements = x.numel()
        out1 = torch.empty_like(x)
        out2 = torch.empty_like(x)

        BLOCK_SIZE = 128
        grid = (256,)
        _pow_logical_and_kernel[grid](x, y, out1, out2, n_elements,
                                      self.in_features, BLOCK_SIZE=BLOCK_SIZE)
        return out1, out2
