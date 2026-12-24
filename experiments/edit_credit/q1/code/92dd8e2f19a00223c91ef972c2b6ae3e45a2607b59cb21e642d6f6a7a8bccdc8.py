import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(Slices, N0, Out, S, BLOCK: tl.constexpr):
    # torch.repeat_interleave(x, R, dim=0) on a contiguous n-D tensor x.
    # The dim-0 slices x[0..N0-1] are passed as a list of contiguous 1-D tensors
    # Slices[i] = x[i].reshape(-1) (each of length S).  Output layout (C-contig):
    #   out[i*S + j] = x[i][j]  =>  flat output index k maps to slice (k % N0),
    #   offset (k // N0) within that slice.  This is exactly the dim-0 interleave.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    i = offs % N0            # source slice index
    j = offs // N0           # offset within the slice
    val = tl.load(Slices + i * S + j)
    tl.store(Out + offs, val)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = self.repeat_times
        if isinstance(x, (list, tuple)):
            # Harness passes the dim-0 slices as a list of tensors.
            slices = [torch.as_tensor(t).reshape(-1).contiguous() for t in x]
            N0 = len(slices)
            S = slices[0].numel()
            out_shape = (N0 * R, *slices[0].shape)
            out = torch.empty(out_shape, device=slices[0].device, dtype=slices[0].dtype)
        else:
            x = torch.as_tensor(x)
            if not x.is_contiguous():
                x = x.contiguous()
            slices = [x[i].reshape(-1).contiguous() for i in range(x.shape[0])]
            N0 = len(slices)
            S = slices[0].numel()
            out_shape = (N0 * R, *x.shape[1:])
            out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        total = out.numel()
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _repeat_interleave_kernel[grid](slices, N0, out, S, BLOCK=BLOCK)
        return out
