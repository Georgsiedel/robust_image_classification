"""
Clean and corrupted per-class accuracy for the RadarMicroDoppler models (complements experiments/eval.py, which reports accuracy only).
The corrupted test sets are generated once with the repo's transforms, seeds, batch size and worker count, then all models are evaluated.
Run from the repo root: python experiments/eval_radar_balanced.py out.json 800:3 801:3 ...
"""
import importlib, json, os, sys
sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), 'experiments')]
import numpy as np
import torch
from torch.utils.data import DataLoader
import data
import models
from data import seed_worker


def main():
    out, exps = sys.argv[1], [tuple(map(int, a.split(':'))) for a in sys.argv[2:]]
    cfg = importlib.import_module(f'experiments.configs.config{exps[0][0]}')
    D = data.DataLoading(dataset=cfg.dataset, validontest=cfg.validontest, run=0, number_workers=cfg.number_workers)
    D.create_transforms(train_aug_strat_orig='None', train_aug_strat_gen='None')
    D.load_base_data(test_only=True)
    track = D.test_tracks
    sets = {'clean': [(x.half(), y) for x, y in DataLoader(D.testset, batch_size=cfg.batchsize)]}
    if cfg.test_on_c and cfg.validontest:
        c = D.load_data_c(subset=False, subsetsize=None, valid_run=False, load_root='../data')
        t = torch.Generator(); t.manual_seed(0)
        for name, ds in c.items():
            sets[name] = [(x.half(), y) for x, y in DataLoader(ds, batch_size=cfg.batchsize, num_workers=6,  # as in run_radar.py
                                                              worker_init_fn=seed_worker, generator=t)]
    names = list(sets)[1:]
    groups = {'c15': names[:15], 'c19': names[:19], 'cbar10': names[19:29]} if names else {}
    res = {}
    for e, runs in exps:
        cfg = importlib.import_module(f'experiments.configs.config{e}')
        for run in range(runs):
            m = getattr(models, cfg.modeltype)(dataset=cfg.dataset, normalized=cfg.normalize, num_classes=D.num_classes,
                                               factor=D.factor, **cfg.modelparams).cuda()
            sd = torch.load(f'{D.trained_models_path}/{cfg.dataset}/{cfg.modeltype}/config{e}_run_{run}.pth', weights_only=True)
            miss = m.load_state_dict({k.replace('module.', ''): v for k, v in sd['model_state_dict'].items()}, strict=False)
            assert not miss.missing_keys, miss
            m.eval(); r = {}
            with torch.no_grad(), torch.amp.autocast('cuda'):
                for name, batches in sets.items():
                    p = torch.cat([m(x.cuda().float()).argmax(1).cpu() for x, _ in batches]).numpy()
                    y = torch.cat([y for _, y in batches]).numpy()
                    cm = np.zeros((D.num_classes,) * 2, int); np.add.at(cm, (y, p), 1)
                    r[name] = {'acc': 100 * float((p == y).mean()), 'bal': 100 * float((cm.diagonal() / cm.sum(1)).mean())}
                    if name == 'clean':
                        r[name]['cm'] = cm.tolist()
                        # majority vote over the windows of a track
                        votes = [(np.bincount(p[track == k], minlength=D.num_classes).argmax() == y[track == k][0]) for k in np.unique(track)]
                        r[name]['track_acc'] = 100 * float(np.mean(votes))
            for g, ns in groups.items():
                r[g] = {k: float(np.mean([r[n][k] for n in ns])) for k in ('acc', 'bal')}
            res[f'{e}_{run}'] = r
            print(e, run, {k: r[k] for k in ['clean', *groups]}, flush=True)
    json.dump(res, open(out, 'w'))


if __name__ == '__main__':
    main()
