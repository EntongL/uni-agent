import torch
import triton
import triton.language as tl


@triton.jit
def _index_put_kernel(tensor_ptr, indices_ptr, values_ptr, out_ptr,
                       n_indices, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid
    if idx < n_indices:
        pos = tl.load(indices_ptr + idx)
        val = tl.load(values_ptr + idx)
        tl.store(out_ptr + pos, val)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, indices):
        super().__init__()
        self.input_size = input_size
        self.indices = indices
        self.tensor = torch.nn.Parameter(torch.randn(*input_size))

    def forward(self, values):
        tensor = self.tensor
        indices = self.indices[0]
        n_indices = indices.shape[0]
        out = tensor.clone()
        grid = (n_indices,)
        _index_put_kernel[grid](
            tensor, indices, values, out, n_indices, BLOCK=1,
        )
        return out
