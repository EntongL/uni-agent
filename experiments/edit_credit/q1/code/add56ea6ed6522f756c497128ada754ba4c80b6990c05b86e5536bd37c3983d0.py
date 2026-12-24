import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_clamp_kernel(X, Y, N_OUT, RED, BLOCK_N: tl.constexpr, BLOCK_R: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, BLOCK_R)
    for base in range(pid, N_OUT, tl.num_programs(0)):
        acc = tl.zeros((BLOCK_R,), dtype=X.dtype.element_ty)
        for c0 in tl.range(0, RED, BLOCK_N):
            offs = base * RED + c0 + r
            m = (c0 + r) < RED
            vals = tl.load(X + offs, mask=m, other=0.0)
            acc += vals
        res = acc / RED
        res = tl.minimum(tl.maximum(res, 0.0), 1.0)
        tl.store(Y + base * RED + r, res, mask=r < RED)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        # mean over dim == self.input_size (contiguous last-dim reduction)
        red = shape[self.input_size]
        out_shape = shape[:self.input_size] + shape[self.input_size + 1:]
        n_out = 1
        for s in out_shape:
            n_out *= s
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        BLOCK_R = triton.next_power_of_2(max(1, red))
        BLOCK_N = 256
        grid = (256,)
        _mean_clamp_kernel[grid](x, out, n_out, red, BLOCK_N=BLOCK_N, BLOCK_R=BLOCK_R)
        return out
