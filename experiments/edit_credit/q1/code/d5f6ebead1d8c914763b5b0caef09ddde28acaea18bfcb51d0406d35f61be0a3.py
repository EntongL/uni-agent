import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(X, Y, HALF, D, OUT_NUMEL, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < OUT_NUMEL
    # output flat index -> (i, j, k) where i in [0,HALF), j,k in [0,D)
    k = offs % D
    tmp = offs // D
    j = tmp % D
    i = tmp // D
    # input dims: (2*HALF, D, D); in_index = i*DD + j*D + k, DD = D*D
    DD = D * D
    in_a = (i * 2) * DD + j * D + k
    in_b = (i * 2 + 1) * DD + j * D + k
    a = tl.load(X + in_a, mask=mask)
    b = tl.load(X + in_b, mask=mask)
    a = tl.minimum(tl.maximum(a, 0.0), 6.0)
    b = tl.minimum(tl.maximum(b, 0.0), 6.0)
    tl.store(Y + offs, a * b, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, *args):
        # KernelGYM invokes the candidate with model(*inputs) (inputs unpacked
        # from get_inputs()). Be robust to the input arriving as a bare tensor
        # or wrapped in a list/tuple, and always return a single tensor.
        if len(args) == 1 and isinstance(args[0], (list, tuple)):
            x = args[0][0]
        else:
            x = args[0]
        x = x.contiguous()
        S = x.shape
        HALF = S[-2] // 2
        D = S[-1]
        out_shape = list(S)
        out_shape[-2] = HALF
        out = torch.empty(tuple(out_shape), device=x.device, dtype=x.dtype)
        OUT_NUMEL = out.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(OUT_NUMEL, BLOCK_SIZE),)
        _relu6_glu_kernel[grid](x, out, HALF, D, OUT_NUMEL, BLOCK_SIZE=BLOCK_SIZE)
        return out
