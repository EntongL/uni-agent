import torch
import triton
import triton.language as tl


@triton.jit
def _stack_add_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    S0, S1, S2,
    dim,
    BLOCK: tl.constexpr,
):
    # output shape:
    # dim 0 -> [3, S0, S1, S2]
    # dim 1 -> [S0, 3, S1, S2]
    # dim 2 -> [S0, S1, 3, S2]
    pid = tl.program_id(0)
    numel = 3 * S0 * S1 * S2
    for start in range(pid * BLOCK, numel, tl.num_programs(0) * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < numel
        if dim == 0:
            # out[k, i, j, l]
            k = idx // (S0 * S1 * S2)
            rem = idx % (S0 * S1 * S2)
            i = rem // (S1 * S2)
            rem2 = rem % (S1 * S2)
            j = rem2 // S2
            l = rem2 % S2
            x_val = tl.load(x_ptr + i * (S1 * S2) + j * S2 + l, mask=mask, other=0.0)
            t1_val = tl.load(t1_ptr + i * (S1 * S2) + j * S2 + l, mask=mask, other=0.0)
            t2_val = tl.load(t2_ptr + i * (S1 * S2) + j * S2 + l, mask=mask, other=0.0)
            if k == 0:
                val = x_val + 1.0
            elif k == 1:
                val = t1_val + 1.0
            else:
                val = t2_val + 1.0
        elif dim == 1:
            # out[i, k, j, l]
            i = idx // (3 * S1 * S2)
            rem = idx % (3 * S1 * S2)
            k = rem // (S1 * S2)
            rem2 = rem % (S1 * S2)
            j = rem2 // S2
            l = rem2 % S2
            x_val = tl.load(x_ptr + i * (S1 * S2) + j * S2 + l, mask=mask, other=0.0)
            t1_val = tl.load(t1_ptr + i * (S1 * S2) + j * S2 + l, mask=mask, other=0.0)
            t2_val = tl.load(t2_ptr + i * (S1 * S2) + j * S2 + l, mask=mask, other=0.0)
            if k == 0:
                val = x_val + 1.0
            elif k == 1:
                val = t1_val + 1.0
            else:
                val = t2_val + 1.0
        else:
            # out[i, j, k, l]
            i = idx // (S1 * 3 * S2)
            rem = idx % (S1 * 3 * S2)
            j = rem // (3 * S2)
            rem2 = rem % (3 * S2)
            k = rem2 // S2
            l = rem2 % S2
            x_val = tl.load(x_ptr + i * (S1 * S2) + j * S2 + l, mask=mask, other=0.0)
            t1_val = tl.load(t1_ptr + i * (S1 * S2) + j * S2 + l, mask=mask, other=0.0)
            t2_val = tl.load(t2_ptr + i * (S1 * S2) + j * S2 + l, mask=mask, other=0.0)
            if k == 0:
                val = x_val + 1.0
            elif k == 1:
                val = t1_val + 1.0
            else:
                val = t2_val + 1.0
        tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape, dim):
        super().__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = torch.nn.Parameter(torch.randn(tensor2_shape))
        self.dim = dim

    def forward(self, x):
        S0, S1, S2 = x.shape
        numel = 3 * S0 * S1 * S2
        out = torch.empty((3, S0, S1, S2) if self.dim == 0
                          else (S0, 3, S1, S2) if self.dim == 1
                          else (S0, S1, 3, S2),
                          device=x.device, dtype=x.dtype)
        grid = (256,)
        _stack_add_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            S0, S1, S2,
            self.dim,
            BLOCK=1024,
        )
        return out
