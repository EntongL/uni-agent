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
                         BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs_i = tl.arange(0, BLOCK_I)
    offs_j = tl.arange(0, BLOCK_J)

    idx = tl.load(index_ptr + pid_b * J + pid_j * BLOCK_J + offs_j,
                  mask=offs_j < J, other=0).to(tl.int32)

    # gather x[b, index[b, j]] for each j -> shape (BLOCK_J, BLOCK_I)
    gathered = tl.load(x_ptr + pid_b * I + idx[:, None] * I + offs_i[None, :],
                       mask=(offs_i[None, :] < I), other=0.0)

    rounded = _bankers_round(gathered)

    out = tl.trans(rounded)  # (BLOCK_I, BLOCK_J) -> rows=i, cols=j

    # out[b, j, i] -> offset = b*(J*I) + j*I + i
    tl.store(out_ptr + pid_b * J * I + offs_j[None, :] * I + offs_i[:, None],
             out,
             mask=(offs_i[:, None] < I) & (offs_j[None, :] < J))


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

        out = torch.empty((B, J, I), dtype=x.dtype, device=x.device)

        BLOCK_I = max(triton.next_power_of_2(I), 1)
        BLOCK_J = max(triton.next_power_of_2(J), 1)

        grid = (B, triton.cdiv(J, BLOCK_J))
        _round_gather_kernel[grid](x, index, out, B, I, J,
                                   BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J)
        return out
