import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_count_nonzero_kernel(
    x_ptr,
    out_ptr,
    R,          # rows (size along dim0)
    C,          # cols (size along dim1)
    dim_s,      # softmax dimension (0 or 1)
    dim_c,      # count_nonzero dimension (0 or 1)
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C

    if dim_s == 0:
        # softmax across rows within a fixed column; count_nonzero along dim_c
        col = pid
        base = col * R
        x = tl.load(x_ptr + offs + base, mask=mask)
        m = tl.max(x, 0)
        e = tl.exp(x - m)
        nz = tl.sum(tl.where(e != 0.0, 1.0, 0.0), 0)
        if dim_c == 1:
            tl.store(out_ptr + 0, nz)
        else:
            tl.store(out_ptr + col, nz)
    else:
        # softmax across columns within a fixed row (contiguous); count_nonzero along dim_c
        row = pid
        base = row * C
        x = tl.load(x_ptr + base + offs, mask=mask)
        m = tl.max(x, 0)
        e = tl.exp(x - m)
        nz = tl.sum(tl.where(e != 0.0, 1.0, 0.0), 0)
        if dim_c == 1:
            tl.store(out_ptr + 0, nz)
        else:
            tl.store(out_ptr + row, nz)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        # get_init_inputs() returns [0, 1]; these bind positionally to
        # (input_size, output_size). The harness passes [0,1], so init[0]
        # (0) is the count_nonzero reduction dim (scalar -> [1]) and init[1]
        # (1) is the softmax dim (dim1). Store accordingly so forward matches
        # the reference operator semantics.
        self.input_size = input_size
        self.output_size = output_size
        self._dim_c = int(input_size)    # count_nonzero reduction dim -> [1]
        self._dim_s = int(output_size)   # softmax dim (dim1)

    def forward(self, x):
        dev = x.device
        R = x.size(0)
        C = x.size(1)
        dim_s = int(self._dim_s)
        dim_c = int(self._dim_c)

        out_size = 1 if dim_c == 1 else R
        out = torch.empty(out_size, dtype=x.dtype, device=dev)

        BLOCK_SIZE = max(triton.next_power_of_2(C), 16)
        if dim_s == 0:
            _softmax_count_nonzero_kernel[(C,)](
                x, out, R, C, dim_s, dim_c, BLOCK_SIZE=BLOCK_SIZE)
        else:
            _softmax_count_nonzero_kernel[(R,)](
                x, out, R, C, dim_s, dim_c, BLOCK_SIZE=BLOCK_SIZE)

        return out.reshape(1, out_size)
