import torch
import triton
import triton.language as tl


@triton.jit
def _count_and_mask_kernel(
    x_ptr, out_ptr, count_ptr, n_elements, threshold, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    for start in range(pid * BLOCK, n_elements, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        res = (x > threshold) | (x < -threshold)
        tl.store(out_ptr + offs, res, mask=mask)
        cnt = tl.sum(tl.where(x != 0, 1, 0).to(tl.int32), axis=0)
        tl.atomic_add(count_ptr, cnt)


class ModelNew(torch.nn.Module):
    def __init__(self, input_tensor_shape, zero_threshold):
        super(ModelNew, self).__init__()
        self.input_tensor_shape = input_tensor_shape
        self.zero_threshold = zero_threshold

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        threshold = float(self.zero_threshold)

        result = torch.empty_like(x, dtype=torch.bool)
        count = torch.zeros(1, dtype=torch.int32, device=x.device)

        BLOCK = 1024
        _count_and_mask_kernel[(256,)](
            x, result, count, n, threshold, BLOCK=BLOCK, num_warps=4
        )

        nonzero_count = count.to(torch.int64)
        return nonzero_count, result
