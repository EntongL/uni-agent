import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, out_ptr, count_ptr, threshold, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        res = (x > threshold) | (x < -threshold)
        tl.store(out_ptr + offs, res, mask=mask)
        n_nonzero = tl.sum((x != 0).to(tl.int64))
        tl.atomic_add(count_ptr, n_nonzero)


class ModelNew(torch.nn.Module):
    def __init__(self, input_tensor_shape, zero_threshold):
        super(ModelNew, self).__init__()
        self.input_tensor_shape = input_tensor_shape
        self.zero_threshold = zero_threshold

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        threshold = self.zero_threshold

        result = torch.empty_like(x, dtype=torch.bool)
        count = torch.zeros((), dtype=torch.int64, device=x.device)

        BLOCK = 1024
        grid = (256,)
        _fused_kernel[grid](x, result, count, threshold, n_elements, BLOCK=BLOCK)

        return count, result
