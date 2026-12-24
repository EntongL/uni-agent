import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bankers_round(x):
    # torch.round = round half to even (banker's rounding)
    f = tl.floor(x + 0.5)
    # tie when x == floor(x + 0.5) - 0.5 ; then go to the even integer
    is_neg = x < 0
    is_tie = tl.floor(x * 2.0) == x * 2.0
    # if tie and not negative, subtract 1 to land on the even integer
    f = f - (is_tie & (is_neg == 0)).to(tl.float32)
    return f


@triton.jit
def _round_gather_kernel(x_ptr, index_ptr, out_ptr,
                         B, I, J,
                         BLOCK_J: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs_j = tl.arange(0, BLOCK_J)
    j0 = pid_j * BLOCK_J
    valid = (j0 + offs_j) < J

    # index[b, j] for each j in this row-block -> (BLOCK_J,)
    idx = tl.load(index_ptr + pid_b * J + j0 + offs_j, mask=valid, other=0).to(tl.int32)

    # gather x[b, index[b, j]] for each j -> (BLOCK_J,)
    vals = tl.load(x_ptr + pid_b * I + idx, mask=valid, other=0.0)

    rounded = _bankers_round(vals)

    # flat output offset = b*J + j (row-major over (B, J))
    tl.store(out_ptr + pid_b * J + j0 + offs_j, rounded, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.num_classes = num_classes

    def forward(self, x, index):
        x = x.contiguous()
        index = index.contiguous()
        B, I = x.shape
        J = index.shape[1]

        out = torch.empty((B * J,), dtype=x.dtype, device=x.device)

        BLOCK_J = max(triton.next_power_of_2(J), 1)

        grid = (B, triton.cdiv(J, BLOCK_J))
        _round_gather_kernel[grid](x, index, out, B, I, J,
                                   BLOCK_J=BLOCK_J)
        return out
