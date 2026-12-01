"""Shapes / identity check: padded-warm PackTF(n_cond=20) == r7a PackTF(16) on real test rows at k=1, and its output does not depend on k at step 0."""
import sys, numpy as np, torch
sys.path.insert(0, '/mnt/nvme_stage2/aide_sai_micro_ft/train'); sys.path.insert(0, '/data/tomas-emulator')
import simple_models as SM
ck = '/mnt/nvme_stage2/aide_sai_micro_ft/ckpt/r7a/final.pt'; sd = torch.load(ck, map_location='cuda'); sd = dict(sd.get('model', sd))
a = SM.PackTF(256, 4, 4, 4, 2).cuda(); a.load_state_dict(sd); b = SM.PackTF(256, 4, 4, 4, 2, n_cond=20).cuda()
w = sd['tin.weight']; sd['tin.weight'] = torch.cat([w, torch.zeros(w.shape[0], 4, device='cuda')], 1)
w = sd['gin.weight']; sd['gin.weight'] = torch.cat([w[:, :18], torch.zeros(w.shape[0], 4, device='cuda'), w[:, 18:]], 1); b.load_state_dict(sd)
s = torch.from_numpy(np.load('ds/rk_test_s.npy')[:4096]).cuda(); c = torch.from_numpy(np.load('ds/rk_test_c.npy')[:4096]).cuda()
with torch.no_grad(): ya = a(s, c[:, :16]); yb = b(s, c); c0 = c.clone(); c0[:, 16:] = 0; yb0 = b(s, c0)
print('s', tuple(s.shape), 'c', tuple(c.shape), 'out', tuple(yb.shape)); print('max |r7a - padded(k)|', float((ya - yb).abs().max()), ' max |padded(k) - padded(k=1)|', float((yb - yb0).abs().max()))
