import torch
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(inp, out, HW, B):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # total number of 4096-element tiles = B * HW / 4096
    # each tile is aligned to a batch boundary
    tiles_per_batch = HW // 4096
    total_tiles = B * tiles_per_batch
    for tile_idx in range(pid, total_tiles, num_progs):
        b = tile_idx // tiles_per_batch
        tile_in_batch = tile_idx % tiles_per_batch
        hw_off = tile_in_batch * 4096
        offs = hw_off + tl.arange(0, 4096)
        base = b * 3 * HW
        v0 = tl.load(inp + base + offs)
        v1 = tl.load(inp + base + HW + offs)
        v2 = tl.load(inp + base + 2 * HW + offs)
        t0 = 2.0 / (1.0 + tl.exp(-2.0 * v0)) - 1.0
        t1 = 2.0 / (1.0 + tl.exp(-2.0 * v1)) - 1.0
        t2 = 2.0 / (1.0 + tl.exp(-2.0 * v2)) - 1.0
        mx = tl.maximum(t0, tl.maximum(t1, t2))
        e0 = tl.exp(t0 - mx)
        e1 = tl.exp(t1 - mx)
        e2 = tl.exp(t2 - mx)
        denom = e0 + e1 + e2
        tl.store(out + base + offs, e0 / denom)
        tl.store(out + base + HW + offs, e1 / denom)
        tl.store(out + base + 2 * HW + offs, e2 / denom)


class ModelNew(torch.nn.Module):
    def forward(self, x):
        inp = x.contiguous()
        out = torch.empty_like(inp)
        B, C, H, W = inp.shape
        HW = H * W
        grid = (256,)
        _tanh_softmax_kernel[grid](inp, out, HW, B)
        return out
