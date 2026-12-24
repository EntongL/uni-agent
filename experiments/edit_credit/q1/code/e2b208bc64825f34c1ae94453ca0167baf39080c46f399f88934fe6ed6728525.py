import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_clamp_kernel(X, Y, N_OUT, RED, BLOCK_R: tl.constexpr):
    # Reduce mean over the last (contiguous) dim == self.input_size, then clamp to [0,1].
    # X: (N_OUT, RED) contiguous. Y: (N_OUT,).
    # Scalar (non-block) form for maximum portability across Triton versions.
    pid = tl.program_id(0)
    for base in range(pid, N_OUT, tl.num_programs(0)):
        acc = 0.0
        for c in range(0, RED):
            v = tl.load(X + base * RED + c)
            acc += v
        res = acc / RED
        res = tl.minimum(tl.maximum(res, 0.0), 1.0)
        tl.store(Y + base, res)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        red = shape[self.input_size]
        out_shape = shape[:self.input_size] + shape[self.input_size + 1:]
        n_out = 1
        for s in out_shape:
            n_out *= s
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        BLOCK_R = triton.next_power_of_2(max(1, red))
        grid = (256,)
        _mean_clamp_kernel[grid](x, out, n_out, red, BLOCK_R=BLOCK_R)
        return out
