import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, out_ptr, cnt_ptr, n, threshold, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    total = 0
    for start in range(pid * BLOCK, n, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        res = (x > threshold) | (x < -threshold)
        tl.store(out_ptr + offs, res, mask=mask)
        total += tl.sum((x != 0).to(tl.int32), axis=0)
    tl.atomic_add(cnt_ptr, total)


class ModelNew(torch.nn.Module):
    def __init__(self, input_tensor_shape, zero_threshold):
        super(ModelNew, self).__init__()
        self.input_tensor_shape = input_tensor_shape
        self.zero_threshold = zero_threshold

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        BLOCK = 1024
        grid = 256

        out_thr = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        cnt = torch.zeros(1, dtype=torch.int32, device=x.device)
        _fused_kernel[(grid,)](x, out_thr, cnt, n, self.zero_threshold, BLOCK=BLOCK)
        nonzero_count = cnt.to(torch.int64)

        return nonzero_count, out_thr
