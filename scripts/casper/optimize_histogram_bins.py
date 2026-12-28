"""
Grid search for the histogram-baseline bin counts used by
test_and_baseline_model_output.py.

The histogram estimate of p(y | x) is built from the training data with
hist_in_pt uniform bins per (scaled) input and hist_out_pt bins per
(margin-free scaled) output, and scored by the summed NLL of the validation
data that land in populated bins (the criterion used originally in
scripts/breeze/model_output.ipynb).

Observation noise x_obs = x + k * sigma_train * eps (sigma_train from the model's
train_noise_frac, as in evaluate_model.py) is added to the training inputs
(seed 2028, the same draws test_and_baseline_model_output.py uses to build its
histogram) and to the validation inputs (seed 2029).

Writes
    <save_path>/histogram_bin_search_<model>_noise<k>x.nc   full grid of scores
    <bins_file>                                             optimal bins (yaml, merged per model)

usage:
    python optimize_histogram_bins.py --models 20261205T071845 --noise-mult 1
"""
import os
import sys
import argparse
import datetime

import numpy as np
import xarray as xr
import yaml

dirP_str = os.path.join(os.environ['HOME'], 'Python', 'aerosol-scattering', 'library')
if dirP_str not in sys.path:
    sys.path.append(dirP_str)

import evid_nn
import data

HIST_NOISE_SEED = 2028   # training-input noise (matches test_and_baseline_model_output.py)
VALID_NOISE_SEED = 2029  # validation-input noise


def row_keys(bins, n_bins):
    """
    map each row of integer bin indices (N x D) to a sortable 1D key.
    Uses an int64 mixed-radix code when it fits, otherwise a byte view.
    n_bins: number of bins for each column (length D)
    """
    n_bins = np.asarray(n_bins, dtype=object)
    if np.prod(n_bins) < 2**62:
        key = np.zeros(bins.shape[0], dtype=np.int64)
        for d in range(bins.shape[1]):
            key = key*np.int64(n_bins[d]) + bins[:, d].astype(np.int64)
        return key
    a = np.ascontiguousarray(bins.astype(np.int16))
    return a.view(np.dtype((np.void, a.dtype.itemsize*a.shape[1]))).ravel()


def lookup_counts(train_keys, query_keys):
    """counts of each query key among train_keys (0 where absent)"""
    uniq, counts = np.unique(train_keys, return_counts=True)
    idx = np.clip(np.searchsorted(uniq, query_keys), 0, len(uniq)-1)
    match = uniq[idx] == query_keys
    out = np.zeros(len(query_keys), dtype=float)
    out[match] = counts[idx[match]]
    return out


def score_bins(x_train, u_train, x_valid, u_valid, hist_in_pt, hist_out_pt):
    D_in, D_out = x_train.shape[1], u_train.shape[1]
    xb_t = np.clip(np.floor(x_train*hist_in_pt).astype(np.int64), 0, hist_in_pt-1)
    xb_v = np.clip(np.floor(x_valid*hist_in_pt).astype(np.int64), 0, hist_in_pt-1)
    yb_t = np.clip(np.floor(u_train*hist_out_pt).astype(np.int64), 0, hist_out_pt-1)
    yb_v = np.clip(np.floor(u_valid*hist_out_pt).astype(np.int64), 0, hist_out_pt-1)
    nb = [hist_in_pt]*D_in + [hist_out_pt]*D_out

    joint = lookup_counts(row_keys(np.hstack((xb_t, yb_t)), nb), row_keys(np.hstack((xb_v, yb_v)), nb))
    marg = lookup_counts(row_keys(xb_t, nb[:D_in]), row_keys(xb_v, nb[:D_in]))
    with np.errstate(divide='ignore', invalid='ignore'):
        cond = np.where(marg > 0, joint/marg, 0.0)
    ok = cond > 0
    # density in the margin-free label space so the criterion is identical to the
    # original search (a native-space density adds a per-sample constant that, summed
    # over a coverage that varies with the bins, would shift the optimum)
    nll = -np.log(cond[ok]*hist_out_pt**2)
    return {'nll_sum': np.sum(nll), 'nll_mean': np.mean(nll), 'coverage': np.mean(ok),
            'input_coverage': np.mean(marg > 0)}


def main():
    parser = argparse.ArgumentParser(description='optimize histogram baseline bin counts on validation data')
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--noise-mult', type=float, default=0.0)
    parser.add_argument('--model-path', default=None)
    parser.add_argument('--save-path', default='/glade/derecho/scratch/mhayman/aerosol_poly_nn/output_analysis/')
    parser.add_argument('--bins-file', default=None,
                        help='yaml of optimal bins to update (default eval_config/histogram_bins_noise<k>x.yml)')
    args = parser.parse_args()

    k = args.noise_mult
    # same grid as the original search in model_output.ipynb
    hist_in_pt_range = np.unique(np.round(np.logspace(1.5, 2.5, 10)).astype(int))
    hist_out_pt_range = np.unique(np.round(np.logspace(1.5, 2.3, 7)).astype(int))
    bins_file = args.bins_file or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                               'eval_config', f'histogram_bins_noise{k:g}x.yml')

    for model_str in args.models:
        print(f"\n==== model {model_str}, noise x{k:g}")
        conf, _ = evid_nn.load_poly_nn_model(model_str, name_str='hyper_best', path=args.model_path)
        x_scaler = evid_nn.rescale(0, 1)
        x_scaler.set_config(**conf['save_model']['x_scaler'])
        y_scaler = evid_nn.rescale(0, 1)
        y_scaler.set_config(**conf['save_model']['y_scaler'])
        label_margin = float(conf['save_model']['y_scaler'].get('min_value', 0.0))
        label_span = 1.0 - 2.0*label_margin

        def load(prefix):
            ds = xr.open_dataset(os.path.join(conf['data'][f'{prefix}data_path'], conf['data'][f'{prefix}data_file']))
            x_arr, y_arr, _, _, _ = data.build_training_array(ds, conf)
            x = x_scaler.scale(np.log(x_arr.values))
            u = (y_scaler.scale(np.log(y_arr.values)) - label_margin)/label_span
            return x, u

        x_train, u_train = load('')
        x_valid, u_valid = load('valid_')
        print(f"train {x_train.shape}, valid {x_valid.shape}")

        base_frac = np.array(data.get_input_noise_frac(conf, 'train_noise_frac'))
        sigma = np.log(1 + base_frac).reshape(1, -1)/np.reshape(x_scaler.gain, (1, -1))
        if k != 0:
            if np.all(sigma == 0):
                print('WARNING: train_noise_frac is zero for all inputs; noise has no effect')
            x_train = x_train + k*sigma*np.random.default_rng(HIST_NOISE_SEED).standard_normal(x_train.shape)
            x_valid = x_valid + k*sigma*np.random.default_rng(VALID_NOISE_SEED).standard_normal(x_valid.shape)

        res = {key: np.full((len(hist_in_pt_range), len(hist_out_pt_range)), np.nan)
               for key in ['nll_sum', 'nll_mean', 'coverage', 'input_coverage']}
        for i, n_in in enumerate(hist_in_pt_range):
            for j, n_out in enumerate(hist_out_pt_range):
                r = score_bins(x_train, u_train, x_valid, u_valid, n_in, n_out)
                for key in res:
                    res[key][i, j] = r[key]
                print(f"input bins {n_in}, output bins {n_out}: sum {r['nll_sum']:.6g}, "
                      f"mean {r['nll_mean']:.4f}, coverage {r['coverage']:.4f}", flush=True)

        i_opt, j_opt = np.unravel_index(np.argmin(res['nll_sum']), res['nll_sum'].shape)
        opt = {'input_bins': int(hist_in_pt_range[i_opt]), 'output_bins': int(hist_out_pt_range[j_opt])}
        print(f"model: {model_str}\noptimal input bins: {opt['input_bins']}\noptimal output bins: {opt['output_bins']}")
        edge = []
        if i_opt in (0, len(hist_in_pt_range)-1):
            edge.append('input')
        if j_opt in (0, len(hist_out_pt_range)-1):
            edge.append('output')
        if edge:
            print(f"WARNING: optimum is on the edge of the {' and '.join(edge)} bin grid")

        ds_out = xr.Dataset(
            {key: (('input_bins', 'output_bins'), val) for key, val in res.items()},
            coords={'input_bins': hist_in_pt_range, 'output_bins': hist_out_pt_range},
            attrs={'model': model_str, 'noise_multiplier': k, 'base_noise_frac': base_frac.tolist(),
                   'hist_noise_seed': HIST_NOISE_SEED, 'valid_noise_seed': VALID_NOISE_SEED,
                   'label_margin': label_margin,
                   'criterion': 'nll_sum: summed validation NLL over samples in populated histogram bins '
                                '(margin-free scaled label space); coverage: fraction of validation samples scored',
                   'optimal_input_bins': opt['input_bins'], 'optimal_output_bins': opt['output_bins'],
                   'created': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
        os.makedirs(args.save_path, exist_ok=True)
        fname = os.path.join(args.save_path, f"histogram_bin_search_{model_str}_noise{k:g}x.nc")
        ds_out.to_netcdf(fname)
        print(f"saved {fname}")

        # merge into the bins yaml (re-read so parallel jobs for other models are kept)
        bins = {}
        if os.path.exists(bins_file):
            with open(bins_file) as f:
                bins = yaml.safe_load(f) or {}
        bins[model_str] = opt
        with open(bins_file, 'w') as f:
            yaml.safe_dump(bins, f, sort_keys=True)
        print(f"updated {bins_file}")


if __name__ == '__main__':
    main()
