import torch
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(inp, out, HW, B):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # total number of (b, hw) positions = B * HW
    # each program handles a strided set of HW-sized blocks
    # each block is one full batch row (HW elements)
    total_blocks = B
    for blk in range(pid, total_blocks, num_progs):
        # blk is the batch index
        # process HW elements in chunks
        for hw_start in range(0, HW, 8192):
            offs = hw_start + tl.arange(0, 8192)
            mask = offs < HW
            ptr0 = (blk * 3 + 0) * HW + offs
            ptr1 = (blk * 3 + 1) * HW + offs
            ptr2 = (blk * 3 + 2) * HW + offs
            v0 = tl.load(inp + ptr0, mask=mask, other=0.0)
            v1 = tl.load(inp + ptr1, mask=mask, other=0.0)
            v2 = tl.load(inp + ptr2, mask=mask, other=0.0)
            t0 = 2.0 / (1.0 + tl.exp(-2.0 * v0)) - 1.0
            t1 = 2.0 / (1.0 + tl.exp(-2.0 * v1)) - 1.0
            t2 = 2.0 / (1.0 + tl.exp(-2.0 * v2)) - 1.0
            mx = tl.maximum(t0, tl.maximum(t1, t2))
            e0 = tl.exp(t0 - mx)
            e1 = tl.exp(t1 - mx)
            e2 = tl.exp(t2 - mx)
            denom = e0 + e1 + e2
            tl.store(out + ptr0, e0 / denom, mask=mask)
            tl.store(out + ptr1, e1 / denom, mask=mask)
            tl.store(out + ptr2, e2 / denom, mask=mask)


class ModelNew(torch.nn.Module):
    def forward(self, x):
        inp = x.contiguous()
        out = torch.empty_like(inp)
        B, C, H, W = inp.shape
        HW = H * W
        grid = (256,)
        _tanh_softmax_kernel[grid](inp, out, HW, B)
        return out
