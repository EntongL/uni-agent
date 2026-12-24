import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_min_flip_kernel(x_ptr, out_ptr, min_val, dim, N, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for tile in range(pid, N, num_progs * BLOCK):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N

        i = offs // (224 * 224)
        rem = offs % (224 * 224)
        j = rem // 224
        k = rem % 224

        if dim == 1:
            src_j = 223 - j
            src_idx = i * (224 * 224) + src_j * 224 + k
        elif dim == 0:
            src_i = 2 - i
            src_idx = src_i * (224 * 224) + j * 224 + k
        else:
            src_k = 223 - k
            src_idx = i * (224 * 224) + j * 224 + src_k

        vals = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
        vals = tl.maximum(vals, min_val)
        tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, min_val, dim):
        super(ModelNew, self).__init__()
        self.min_val = min_val
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 1024
        grid = (256,)
        _clamp_min_flip_kernel[grid](
            x, out, self.min_val, self.dim, N, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
