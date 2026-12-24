import torch
import triton
import triton.language as tl


@triton.jit
def _copy_tile(Src, Dst, S, BLOCK: tl.constexpr):
    # Copy one contiguous dim-0 slice (S elements) into its output slot.
    # This is the elementwise copy that realizes repeat_interleave(dim=0).
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    val = tl.load(Src + offs)
    tl.store(Dst + offs, val)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = self.repeat_times
        if isinstance(x, (list, tuple)):
            # Harness hands us the dim-0 slices as a list of tensors.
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

        # out layout: out[i*R + r, ...] = slices[i].  Each (slice i, copy r)
        # occupies a contiguous S-element block at offset (i*R + r)*S.
        grid = (triton.cdiv(S, 1024),)
        for i in range(N0):
            src = slices[i]
            for r in range(R):
                dst = out[i * R + r].reshape(-1)
                _copy_tile[grid](src, dst, S, BLOCK=1024)
        return out
