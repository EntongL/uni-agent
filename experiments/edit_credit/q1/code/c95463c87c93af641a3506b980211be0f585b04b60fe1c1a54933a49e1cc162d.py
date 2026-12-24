import torch
import triton
import triton.language as tl


@triton.jit
def _softplus_scatter_kernel(
    x_ptr, indices_ptr, src_ptr, out_ptr,
    input_size, num_classes, BLOCK: tl.constexpr
):
    # x: [batch, input_size], indices: [batch, num_classes], src: [batch, num_classes]
    # out = scatter(softplus(x), dim=1, indices, src)
    # Each program handles one row.
    row = tl.program_id(0)
    x_base = row * input_size
    idx_base = row * num_classes
    src_base = row * num_classes

    # compute softplus(x) for this row and store to out
    for i in range(0, input_size, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < input_size
        vals = tl.load(x_ptr + x_base + offs, mask=mask, other=0)
        # softplus: log(1 + exp(x))
        sp = tl.log(1 + tl.exp(vals))
        tl.store(out_ptr + x_base + offs, sp, mask=mask)

    # scatter: for each class j, out[row, indices[row, j]] = src[row, j]
    for j in range(num_classes):
        idx = tl.load(indices_ptr + idx_base + j)
        val = tl.load(src_ptr + src_base + j)
        tl.store(out_ptr + x_base + idx, val)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, num_classes, dim):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes
        self.dim = dim

    def forward(self, x, indices, src):
        batch_size = x.shape[0]
        out = torch.empty_like(x)
        _softplus_scatter_kernel[(batch_size,)](
            x, indices, src, out,
            self.input_size, self.num_classes,
            BLOCK=1024
        )
        return out
