import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_sum(pred_ptr, target_ptr, out_ptr, n_elements,
                   BLOCK_SIZE: tl.constexpr):
    """Compute sum of per-element smooth-L1 (Huber) loss into out_ptr[0]."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    local = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        p = tl.load(pred_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        t = tl.load(target_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        d = tl.abs(p - t)
        loss = tl.where(d <= 1.0, 0.5 * d * d, d - 0.5)
        local += tl.where(mask, loss, 0.0)
    # reduce within block then atomic-add into the single output slot
    part = tl.sum(local, axis=0)
    tl.atomic_add(out_ptr, part)


class ModelNew(nn.Module):
    def forward(self, predictions, targets):
        pred = predictions.contiguous()
        tgt = targets.contiguous()
        n = pred.numel()
        out = torch.zeros(1, dtype=torch.float32, device=pred.device)
        grid = (256,)
        _smooth_l1_sum[grid](pred, tgt, out, n, BLOCK_SIZE=4096)
        # mean reduction (smooth_l1_loss default reduction='mean')
        return out[0] / n


if __name__ == "__main__":
    torch.manual_seed(0)
    bs = 32768
    scale = torch.rand(())
    p = torch.rand(bs) * scale
    t = torch.rand(bs)
    ref = torch.nn.functional.smooth_l1_loss(p, t)
    m = ModelNew()
    got = m(p, t)
    print("ref", ref.item(), "got", got.item(),
          "diff", abs(ref.item() - got.item()))
