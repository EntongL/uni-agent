import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_topk_kernel(
    x_ptr,
    out_ptr,
    batch_size,
    input_size,
    k,
    topk,
    BLOCK: tl.constexpr,
):
    # Each program handles one row of the (batch_size, input_size) matrix.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for row in range(pid, batch_size, nprog):
        cols = tl.arange(0, BLOCK)
        mask = cols < input_size
        # triu(x, k): keep element when col - row >= k  =>  col >= row + k
        keep = (cols >= row + k) & mask
        xv = tl.load(x_ptr + row * input_size + cols, mask=mask, other=0.0)

        # Iteratively extract the top-`topk` largest values.
        for t in range(topk):
            m = tl.max(xv)
            idx = tl.argmax(xv, axis=0)
            tl.store(out_ptr + row * topk + t, m)
            # remove the selected element (by index) for the next iteration
            xv = tl.where(cols == idx, float("-inf"), xv)

        # Zero-pad the tail (positions beyond the eligible count) to match
        # torch.topk on short rows. Eligible count = input_size - row - k.
        for t in range(topk):
            valid = (t < input_size - row - k).to(tl.float32)
            v = tl.load(out_ptr + row * topk + t)
            tl.store(out_ptr + row * topk + t, v * valid)


def _triu_topk(x, k, topk):
    batch_size, input_size = x.shape
    out = torch.empty((batch_size, topk), dtype=x.dtype, device=x.device)
    BLOCK = 128
    grid = (min(batch_size, 256),)
    _triu_topk_kernel[grid](
        x, out, batch_size, input_size, k, topk, BLOCK=BLOCK,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, input_size, k, topk, batch_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.k = k
        self.topk = topk
        self.batch_size = batch_size

    def forward(self, x):
        return _triu_topk(x, self.k, self.topk)
