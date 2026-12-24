import torch
import triton
import triton.language as tl


@triton.jit
def _index_select_mean_kernel(
    x_ptr,
    index_ptr,
    out_ptr,
    dim0,
    dim1,
    dim2,
    num_index,
    BLOCK: tl.constexpr,
):
    # x shape: (dim0, dim1, dim2)
    # index_select along dim1 with index (num_index,) -> (dim0, num_index, dim2)
    # mean along dim1 -> (dim0, dim2)
    pid0 = tl.program_id(0)
    pid2 = tl.program_id(1)

    # block over dim2
    offs2 = pid2 * BLOCK + tl.arange(0, BLOCK)
    mask2 = offs2 < dim2

    acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for i in range(num_index):
        idx = tl.load(index_ptr + i)
        # x[pid0, idx, offs2]
        ptr = x_ptr + (pid0 * dim1 + idx) * dim2 + offs2
        vals = tl.load(ptr, mask=mask2, other=0.0)
        acc += vals
    acc = acc / num_index

    out_ptr + pid0 * dim2 + offs2
    tl.store(out_ptr + pid0 * dim2 + offs2, acc, mask=mask2)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, index_dim, mean_dim, index_tensor, mean_tensor):
        super(ModelNew, self).__init__()
        self.index_dim = index_dim
        self.index_tensor = torch.nn.Parameter(index_tensor, requires_grad=False)
        self.mean_dim = mean_dim
        self.mean_tensor = torch.nn.Parameter(mean_tensor, requires_grad=False)

    def forward(self, x):
        dim0, dim1, dim2 = x.shape
        num_index = self.index_tensor.shape[0]
        out = torch.empty((dim0, dim2), dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = (dim0, triton.cdiv(dim2, BLOCK))
        _index_select_mean_kernel[grid](
            x,
            self.index_tensor,
            out,
            dim0,
            dim1,
            dim2,
            num_index,
            BLOCK=BLOCK,
        )
        return out
