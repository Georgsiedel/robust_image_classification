"""Trains and evaluates RadarMicroDoppler configs: python run_radar.py --experiments 800 801 802 803 --runs 3 [--train_only]"""
import argparse
import importlib
import subprocess
import sys

TRAIN = ['epochs', 'learningrate', 'dataset', 'validontest', 'lrschedule', 'lrparams', 'earlystop', 'earlystopPatience', 'optimizer',
         'optimizerparams', 'modeltype', 'modelparams', 'resize', 'aggressive_soft_crop', 'style_orig', 'train_aug_strat_orig',
         'style_gen', 'train_aug_strat_gen', 'style_and_aug_orig', 'style_and_aug_gen', 'loss', 'lossparams', 'trades_loss',
         'trades_lossparams', 'robust_loss', 'robust_lossparams', 'mixup', 'cutmix', 'manifold', 'concurrent_combinations', 'batchsize',
         'number_workers', 'RandomEraseProbability', 'warmupepochs', 'normalize', 'minibatchsize', 'validonc', 'validonadv', 'swa',
         'noise_sparsity', 'noise_patch_scale', 'generated_ratio', 'n2n_deepaugment']
EVAL = ['batchsize', 'dataset', 'modeltype', 'modelparams', 'resize', 'combine_test_corruptions', 'normalize',
        'test_on_c', 'calculate_adv_distance', 'adv_distance_params', 'calculate_autoattack_robustness', 'autoattack_params', 'validontest']

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--experiments', type=int, nargs='+', required=True)
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--train_only', action='store_true')
    p.add_argument('--eval_only', action='store_true')
    p.add_argument('--eval_workers', type=int, default=6, help='part of the seeding of the corrupted test sets, keep it constant')
    a = p.parse_args()
    for e in a.experiments:
        config = importlib.import_module(f'experiments.configs.config{e}')
        if not a.eval_only:
            for run in range(a.runs):
                print(f'##### training experiment {e} run {run}', flush=True)
                subprocess.run([sys.executable, 'experiments/train.py', '--resume=False', f'--run={run}', f'--experiment={e}',
                                '--stylization_first=False', '--kaggle=False'] + [f'--{k}={getattr(config, k)}' for k in TRAIN], check=True)
        if not a.train_only:
            print(f'##### evaluating experiment {e}', flush=True)
            subprocess.run([sys.executable, 'experiments/eval.py', f'--experiment={e}', f'--runs={a.runs}', '--kaggle=False']
                           + [f'--{k}={getattr(config, k)}' for k in EVAL] + [f'--number_workers={a.eval_workers}'], check=True)
