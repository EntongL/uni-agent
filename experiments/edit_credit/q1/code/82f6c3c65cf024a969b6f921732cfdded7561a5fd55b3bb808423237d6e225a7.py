import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr,
    out_ptr,
    count_ptr,
    zero_threshold,
    n_elements,
    BLOCK: tl.constexpr,
):
    # Single kernel launch: each program writes its tile's logical_or
    # output and atomically accumulates its partial nonzero count.
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)

    partial = 0
    for start in range(pid * BLOCK, n_elements, nprogs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)

        res = (x > zero_threshold) | (x < -zero_threshold)
        tl.store(out_ptr + offs, res, mask=mask)

        nz = tl.sum((x != 0).to(tl.int32), axis=0)
        partial += nz

    tl.atomic_add(count_ptr, partial.to(tl.int64))


class ModelNew(torch.nn.Module):
    def __init__(self, input_tensor_shape, zero_threshold):
        super(ModelNew, self).__init__()
        self.input_tensor_shape = input_tensor_shape
        self.zero_threshold = zero_threshold

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        device = x.device

        result = torch.empty_like(x, dtype=torch.bool)
        count = torch.zeros((), dtype=torch.int64, device=device)

        BLOCK = 1024
        grid = (256,)
        _fused_kernel[grid](
            x,
            result,
            count,
            self.zero_threshold,
            n_elements,
            BLOCK=BLOCK,
        )

        return count, result
