"""
Evaluate trained PolyPDF models on held-out data: PDF summaries (percentile
intervals, medians, centroids) and calibration of the predicted distributions
as a function of observation noise.

For each model and each noise multiplier k in the config, the evaluation inputs
are perturbed as
    x_obs = x + k * sigma_train * eps
(sigma_train from the model's train_noise_frac, or base_noise_frac in the config;
the same eps for every k) and the model PDF p(y | x_obs) is evaluated.

Outputs (in save_path):
    full_aggregate_analysis_<model>_<dataset>_noise<k>x.nc
        per-sample results for one noise multiplier
    calibration_summary_<model>_<dataset>.nc
        calibration and accuracy metrics vs noise multiplier
    histogram_data_<model>.nc   (if save_histogram_data)
        scaled inputs/labels of train+valid+test for histogram analysis

Usage:
    python evaluate_model.py -c eval_config/evaluate_model.yml
"""

import os
import sys
import argparse
import datetime

import numpy as np
import torch
import xarray as xr
import yaml
import tqdm

dirP_str = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'library')
if dirP_str not in sys.path:
    sys.path.append(dirP_str)

import evid_nn
import data
import pdf_analysis


def batched_interpolation_with_batched_x(
    a_tnsr: torch.Tensor,
    X_old: torch.Tensor,
    x_new: torch.Tensor
) -> torch.Tensor:
    """
    Interpolates a single 1D tensor (a_tnsr) onto a fixed set of new x-coordinates (x_new),
    using a batch of different original x-coordinate definitions (X_old).

    Args:
        a_tnsr (torch.Tensor): The 1D tensor of y-values to be interpolated. Shape (N,).
        X_old (torch.Tensor): The 2D tensor of original x-coordinates. Shape (B, N).
                              Each row X_old[b, :] defines the x-axis for a_tnsr
                              for that batch item.
        x_new (torch.Tensor): The 1D tensor of new x-coordinates (target points)
                              to interpolate onto. Shape (N_new,).

    Returns:
        torch.Tensor: The interpolated tensor of shape (B, N_new).
    """
    B, N = X_old.shape
    N_new = x_new.shape[0]

    # Ensure all tensors are on the same device
    a_tnsr = a_tnsr.to(X_old.device)
    x_new = x_new.to(X_old.device)

    # Step 1: Find the indices of the two bounding points in X_old for each x_new point.
    # torch.searchsorted needs a sorted_sequence (X_old) and an input (x_new).
    # X_old is (B, N), x_new is (N_new,).
    # searchsorted will broadcast x_new to (B, N_new) and perform the search for each batch.
    # 'right=False' means it finds the index of the first element >= value,
    # so it gives us the index of the right bounding point.
    # FIX: Expand x_new to match the batch dimension of X_old for searchsorted.
    # indices = torch.searchsorted(X_old, x_new.unsqueeze(0).expand(B, -1), right=False) # commented for .continguous fix
    # Resulting 'indices' shape: (B, N_new)

    # FIX: Expand x_new to match the batch dimension of X_old and make it contiguous.
    # We also call .contiguous() on X_old just in case the upstream operations 
    # (like sum and cumsum) fragmented its memory layout.
    
    X_old_contig = X_old.contiguous()
    x_new_contig = x_new.unsqueeze(0).expand(B, -1).contiguous()
    
    indices = torch.searchsorted(X_old_contig, x_new_contig, right=False)

    # Step 2: Clamp indices to handle extrapolation and boundary conditions.
    # idx_left will be the index of the point to the left of x_new.
    # idx_right will be the index of the point to the right of x_new.
    # Clamping ensures indices are within [0, N-1] for valid lookups.
    idx_left = torch.clamp(indices - 1, 0, N - 1)
    idx_right = torch.clamp(indices, 0, N - 1)

    # For points exactly at x_old[i], searchsorted returns i.
    # So idx_left = i-1, idx_right = i.
    # For points < x_old[0], indices = 0, so idx_left = 0, idx_right = 0.
    # For points >= x_old[N-1], indices = N (if N_new is large enough),
    # so idx_left = N-1, idx_right = N-1.

    # Step 3: Get the x-coordinates of the bounding points from X_old.
    # Use torch.gather to select elements from X_old using the computed indices.
    x_left = torch.gather(X_old, 1, idx_left)   # Shape (B, N_new)
    x_right = torch.gather(X_old, 1, idx_right) # Shape (B, N_new)

    # Step 4: Get the corresponding y-values from a_tnsr.
    # a_tnsr is 1D (N,), but idx_left/idx_right are 2D (B, N_new).
    # PyTorch's advanced indexing handles this by broadcasting a_tnsr across the batch.
    y_left = a_tnsr[idx_left]   # Shape (B, N_new)
    y_right = a_tnsr[idx_right] # Shape (B, N_new)

    # Step 5: Calculate the interpolation factor (alpha).
    # Handle potential division by zero if x_left == x_right (e.g., N=1 or clamped points).
    # In such cases, alpha should effectively be 0 or 1, picking one of the y-values.
    denominator = (x_right - x_left)
    alpha = torch.zeros_like(denominator) # Initialize alpha to zeros
    # Only calculate alpha where denominator is not zero
    non_zero_denom_mask = (denominator != 0)
    alpha[non_zero_denom_mask] = (x_new.unsqueeze(0) - x_left)[non_zero_denom_mask] / denominator[non_zero_denom_mask]

    # Step 6: Perform the linear interpolation.
    # This formula naturally handles both interpolation (alpha between 0 and 1)
    # and extrapolation (alpha outside 0-1 range).
    A_interpolated = y_left * (1 - alpha) + y_right * alpha

    return A_interpolated


def analyze_pdf(pdf, density_at_truth, y, x_grid, quantiles):
    """
    per-sample summaries of a batch of 2D PDFs on the uniform grid x_grid.
    y: (B, 2) true labels (scaled).  quantiles: (Q,) tensor.
    returns dict of tensors, '1' = output 1 (dim 1 of pdf), '2' = output 2.
    """
    cdf1, cdf2 = pdf_analysis.marginal_cdfs(pdf, x_grid)
    mom = pdf_analysis.marginal_moments(pdf, x_grid)
    return {
        'q1': batched_interpolation_with_batched_x(x_grid, cdf1, quantiles),
        'q2': batched_interpolation_with_batched_x(x_grid, cdf2, quantiles),
        'mean1': mom['mean1'], 'mean2': mom['mean2'],
        'second1': mom['second1'], 'second2': mom['second2'],
        'pit1': pdf_analysis.cdf_at(cdf1, x_grid, y[:, 0]),
        'pit2': pdf_analysis.cdf_at(cdf2, x_grid, y[:, 1]),
        'hpd': pdf_analysis.hpd_level(pdf, x_grid, density_at_truth),
    }


def summarize(res, ln_gain, levels, percentiles):
    """
    calibration and accuracy metrics for one noise multiplier.
    res: dict of concatenated numpy arrays from analyze_pdf (+ 'y').
    ln_gain: (2,) scaled-label -> natural log conversion factors.
    returns dict of arrays with a leading output dimension (2,) where relevant.
    """
    n_lvl = len(levels)
    out = {k: [] for k in ['coverage', 'pit_mean_offset', 'z_mean', 'spread_factor', 'pit_var_ratio', 'pit_ks',
                           'median_bias_factor', 'median_abs_error_factor', 'interval_width_factor']}
    for o in (1, 2):
        m = pdf_analysis.calibration_metrics(res[f'pit{o}'], levels)
        for k in m:
            out[k].append(m[k])
        # quantile columns: [percentiles..., 0.5, (1-c)/2 and (1+c)/2 for each level]
        q = res[f'q{o}']
        npct = len(percentiles)
        dln = (res['y'][:, o-1] - q[:, npct]) * ln_gain[o-1]   # ln(true) - ln(predicted median)
        out['median_bias_factor'].append(np.exp(np.median(dln)))
        out['median_abs_error_factor'].append(np.exp(np.median(np.abs(dln))))
        widths = [(q[:, npct+2+2*i] - q[:, npct+1+2*i]) * ln_gain[o-1] for i in range(n_lvl)]
        out['interval_width_factor'].append(np.array([np.exp(np.median(w)) for w in widths]))
    out = {k: np.array(v) for k, v in out.items()}
    out['hpd_coverage'], out['hpd_ks'] = pdf_analysis.hpd_coverage(res['hpd'], levels)
    return out


def print_summary(summ, k, output_names, levels, prefix=''):
    lv = '/'.join(f'{int(round(100*c))}' for c in levels)
    print(f'\n{prefix}noise multiplier {k:g}')
    for o, name in enumerate(output_names):
        cov = '/'.join(f'{100*c:.0f}' for c in summ['coverage'][o])
        print(f'  {name}:')
        print(f'    median bias (truth / predicted median): x{summ["median_bias_factor"][o]:.3f}'
              f'   typical error: x{summ["median_abs_error_factor"][o]:.3f}')
        print(f'    central interval width ({lv}%): ' +
              ', '.join(f'x{w:.2f}' for w in summ['interval_width_factor'][o]))
        print(f'    coverage of nominal {lv}% intervals: {cov}%')
        print(f'    spread factor (1 = calibrated, >1 too narrow): {summ["spread_factor"][o]:.3f}'
              f'   bias in predicted std: {summ["z_mean"][o]:+.3f}   PIT KS: {summ["pit_ks"][o]:.3f}')
    cov = '/'.join(f'{100*c:.0f}' for c in summ['hpd_coverage'])
    print(f'  joint HPD coverage of nominal {lv}% regions: {cov}%   KS: {summ["hpd_ks"]:.3f}')


def evaluate_clean_ensemble(model, model_str, ec, x_eval, y_eval, sigma, base_frac, stride, n_total,
                            sample_coords, input_str_lst, output_str_lst, y_scaler, eval_file,
                            x_grid, q_tnsr, percentiles, npct, current_time_str, device):
    """
    input-uncertainty ensemble on clean inputs (the original paper analysis):
    for each noise multiplier k > 0 the PDF is the average of ensemble_size PDFs
    evaluated at x + k * sigma_train * eps (Gaussian, per-input sigma_train from
    train_noise_frac or the noise reference model).  This describes the spread of
    solutions implied by input uncertainty; it is not used for calibration checks.

    Writes ensemble_analysis_<model>_<dataset>_ens<k>x.nc with the n_ens_* / r_ens_*
    variables of the previous analysis files.  data_index holds the indices of the
    evaluated samples in the full evaluation set (sample_stride subsampling).
    """
    dtype = model.dtype
    ens_size = int(ec.get('ensemble_size', 25)) or 25
    bs = int(ec['batch_size'])
    data_index = np.arange(n_total)[::stride]
    n_samp = x_eval.shape[0]
    f32 = lambda a: np.asarray(a, dtype=np.float32)
    torch.manual_seed(ec.get('ensemble_seed', 2030))
    for k in ec['noise_multipliers']:
        if k == 0:
            continue
        ens_sigma = torch.tensor(k * sigma, dtype=dtype, device=device)
        res = {}
        with torch.no_grad():
            for s in tqdm.tqdm(range(0, n_samp, bs), miniters=100, desc=f'clean-input ensemble x{k:g}'):
                xb = torch.tensor(x_eval[s:s+bs], dtype=dtype, device=device)
                yb = torch.tensor(y_eval[s:s+bs], dtype=dtype, device=device)
                pdf_ens = None
                p_true_ens = torch.zeros(xb.shape[0], dtype=dtype, device=device)
                for _ in range(ens_size):
                    xe = xb + torch.randn_like(xb) * ens_sigma
                    p = model.output_pdf(xe)
                    pdf_ens = p if pdf_ens is None else pdf_ens + p
                    p_true_ens += model.fpdf(model.net(xe), yb)
                for name, t in analyze_pdf(pdf_ens/ens_size, p_true_ens/ens_size, yb, x_grid, q_tnsr).items():
                    res.setdefault(name, []).append(t.cpu().numpy())
        r = {name: np.concatenate(a, axis=0) for name, a in res.items()}

        ds = xr.Dataset(coords={'data_index': data_index, 'percentiles': percentiles, 'input_vars': input_str_lst})
        for c, v in sample_coords.items():
            ds = ds.assign_coords({c: ('data_index', v)})
        ds['in_data'] = xr.DataArray(f32(x_eval), dims=('data_index', 'input_vars'),
                                     attrs={'description': 'scaled NN inputs (clean; perturbations only inside the ensemble)'})
        ds['n_act'] = xr.DataArray(f32(y_eval[:, 0]), dims=('data_index',), attrs={'description': f'actual {output_str_lst[0]} (scaled)'})
        ds['r_act'] = xr.DataArray(f32(y_eval[:, 1]), dims=('data_index',), attrs={'description': f'actual {output_str_lst[1]} (scaled)'})
        desc = ' (clean-input ensemble)'
        for o, lab in ((1, 'n'), (2, 'r')):
            ds[f'{lab}_ens_centroid'] = xr.DataArray(f32(r[f'mean{o}']), dims=('data_index',), attrs={'description': f'mean of {output_str_lst[o-1]} marginal (scaled){desc}'})
            ds[f'{lab}2_ens_centroid'] = xr.DataArray(f32(r[f'second{o}']), dims=('data_index',), attrs={'description': f'second moment of {output_str_lst[o-1]} marginal (scaled){desc}'})
            ds[f'{lab}_ens_interval'] = xr.DataArray(f32(r[f'q{o}'][:, :npct]), dims=('data_index', 'percentiles'), attrs={'description': f'{output_str_lst[o-1]} at each percentile of the marginal CDF (scaled){desc}'})
            ds[f'{lab}_ens_median'] = xr.DataArray(f32(r[f'q{o}'][:, npct]), dims=('data_index',), attrs={'description': f'median of {output_str_lst[o-1]} marginal (scaled){desc}'})
            ds[f'{lab}_ens_pit'] = xr.DataArray(f32(r[f'pit{o}']), dims=('data_index',), attrs={'description': f'PIT of {output_str_lst[o-1]}{desc}; not a calibration check (clean inputs)'})
        ds['ens_hpd_level'] = xr.DataArray(f32(r['hpd']), dims=('data_index',), attrs={'description': f'joint HPD level of the true label{desc}'})
        ds['ens_std_width'] = xr.DataArray(ens_sigma.cpu().numpy().squeeze(), dims=('input_vars',),
                                           attrs={'description': 'standard deviation of ensemble perturbations (scaled inputs)'})
        ds.attrs.update({'model': model_str, 'eval_dataset': ec['eval_dataset'], 'eval_file': eval_file,
                         'analysis': 'clean-input ensemble (spread of solutions for input uncertainty); not for calibration',
                         'noise_multiplier': k, 'ensemble_width_multiplier': k, 'base_noise_frac': base_frac.tolist(),
                         'noise_ref_model': ec.get('noise_ref_model') or '', 'ensemble_size': ens_size,
                         'ensemble_seed': ec.get('ensemble_seed', 2030), 'sample_stride': stride,
                         'inputs': ', '.join(input_str_lst), 'outputs': ', '.join(output_str_lst),
                         'y_gain': np.reshape(y_scaler.gain, (-1,)).tolist(), 'y_bias': np.reshape(y_scaler.bias, (-1,)).tolist(),
                         'file_creation_date': current_time_str})
        fname = os.path.join(ec['save_path'], f"ensemble_analysis_{model_str}_{ec['eval_dataset']}_ens{k:g}x.nc")
        ds.to_netcdf(fname)
        print(f'saved {fname}', flush=True)


def evaluate_model(model_str, ec, device):
    current_time_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conf, model = evid_nn.load_poly_nn_model(model_str, name_str=ec['model_name_str'],
                                             path=ec.get('model_path'), device=device)
    model.eval()
    dtype = model.dtype
    x_scaler = evid_nn.rescale(0, 1)
    x_scaler.set_config(**conf['save_model']['x_scaler'])
    y_scaler = evid_nn.rescale(0, 1)
    y_scaler.set_config(**conf['save_model']['y_scaler'])
    x_gain = np.reshape(x_scaler.gain, (1, -1))
    ln_gain = np.reshape(y_scaler.gain, (-1,))   # scaled label -> ln(label)

    levels = list(ec['coverage_levels'])
    percentiles = list(ec['percentiles'])
    # quantiles evaluated per sample: saved percentiles, the median, and the
    # bounds of each nominal central interval (for width statistics)
    q_all = percentiles + [0.5] + [b for c in levels for b in ((1-c)/2, (1+c)/2)]
    npct = len(percentiles)

    # ---- evaluation data ----
    key = {'test': 'test', 'valid': 'valid'}[ec['eval_dataset']]
    eval_file = os.path.join(conf['data'][f'{key}_data_path'], conf['data'][f'{key}_data_file'])
    print(f'Evaluating model {model_str} on {eval_file}')
    eval_in, eval_lab, input_str_lst, output_str_lst, _ = data.build_training_array(xr.open_dataset(eval_file), conf)
    stride = int(ec.get('sample_stride', 1))
    sel = slice(None, None, stride)
    x_eval = x_scaler.scale(np.log(eval_in.values))[sel]
    y_eval = y_scaler.scale(np.log(eval_lab.values))[sel]
    sample_coords = {c: eval_lab[c].values[sel] for c in ['real_index_refraction', 'imag_index_refraction',
                                                          'original_data_index'] if c in eval_lab.coords}
    n_samp = x_eval.shape[0]

    # ---- observation noise ----
    if ec.get('base_noise_frac') is not None:
        base_frac = np.array(ec['base_noise_frac'], dtype=float)
    elif ec.get('noise_ref_model'):
        # noise level from another (noise-trained) model, e.g. to evaluate a zero-noise model
        ref_dir = ec.get('model_path') or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'models'))
        ref_file = os.path.join(ref_dir, f"{ec['model_name_str']}_{ec['noise_ref_model']}_poly_nn_model_config.yaml")
        with open(ref_file) as f:
            ref_conf = yaml.safe_load(f)
        same_inputs = all(ref_conf['data']['wavelength_inputs'].get(v, {}).get('wavelength_lst') == c['wavelength_lst']
                          for v, c in conf['data']['wavelength_inputs'].items())
        assert same_inputs, f"noise_ref_model {ec['noise_ref_model']} has different inputs than {model_str}"
        base_frac = np.array(data.get_input_noise_frac(ref_conf, 'train_noise_frac'))
        print(f"observation noise from model {ec['noise_ref_model']}: {base_frac.tolist()}")
    else:
        base_frac = np.array(data.get_input_noise_frac(conf, 'train_noise_frac'))
    sigma = np.log(1 + base_frac).reshape(1, -1) / x_gain
    if np.all(sigma == 0) and any(k != 0 for k in ec['noise_multipliers']):
        print('WARNING: base noise is zero for all inputs; noise multipliers have no effect')
    eps = np.random.default_rng(ec.get('noise_seed', 2027)).standard_normal(x_eval.shape)

    ens_size = int(ec.get('ensemble_size', 0))
    ens_sigma = torch.tensor(np.log(1 + ec.get('ensemble_width', 0.0)) / x_gain, dtype=dtype, device=device)

    x_grid = model.x_int.detach()
    q_tnsr = torch.tensor(q_all, dtype=dtype, device=device)
    bs = int(ec['batch_size'])
    os.makedirs(ec['save_path'], exist_ok=True)
    summaries, ens_summaries = [], []

    if ec.get('clean_ensemble'):
        # spread analysis only (no calibration summary): see evaluate_clean_ensemble
        evaluate_clean_ensemble(model, model_str, ec, x_eval, y_eval, sigma, base_frac, stride, len(eval_in),
                                sample_coords, input_str_lst, output_str_lst, y_scaler, eval_file,
                                x_grid, q_tnsr, percentiles, npct, current_time_str, device)
        return

    for k in ec['noise_multipliers']:
        x_obs = x_eval + k * sigma * eps
        variants = ['single'] + (['ens'] if ens_size > 0 else [])
        res = {v: {} for v in variants}
        p_model_lst = []
        with torch.no_grad():
            for s in tqdm.tqdm(range(0, n_samp, bs), miniters=100, desc=f'noise x{k:g}'):
                xb = torch.tensor(x_obs[s:s+bs], dtype=dtype, device=device)
                yb = torch.tensor(y_eval[s:s+bs], dtype=dtype, device=device)
                fit_coef = model.net(xb)
                p_true = model.fpdf(fit_coef, yb)
                pdf = model.output_pdf(xb)
                batch_res = {'single': analyze_pdf(pdf, p_true, yb, x_grid, q_tnsr)}
                p_model_lst.append(p_true.cpu().numpy())
                if ens_size > 0:
                    pdf_ens = torch.zeros_like(pdf)
                    p_true_ens = torch.zeros_like(p_true)
                    for _ in range(ens_size):
                        xe = xb + torch.randn_like(xb) * ens_sigma
                        pdf_ens += model.output_pdf(xe)
                        p_true_ens += model.fpdf(model.net(xe), yb)
                    batch_res['ens'] = analyze_pdf(pdf_ens/ens_size, p_true_ens/ens_size, yb, x_grid, q_tnsr)
                for v in variants:
                    for name, t in batch_res[v].items():
                        res[v].setdefault(name, []).append(t.cpu().numpy())
        for v in variants:
            res[v] = {name: np.concatenate(a, axis=0) for name, a in res[v].items()}
            res[v]['y'] = y_eval
        p_model = np.concatenate(p_model_lst)

        # ---- per-sample output (variable names follow the previous analysis files) ----
        f32 = lambda a: np.asarray(a, dtype=np.float32)
        ds = xr.Dataset(coords={'data_index': np.arange(n_samp), 'percentiles': percentiles,
                                'input_vars': input_str_lst})
        for c, v in sample_coords.items():
            ds = ds.assign_coords({c: ('data_index', v)})
        ds['in_data'] = xr.DataArray(f32(x_obs), dims=('data_index', 'input_vars'),
                                     attrs={'description': 'scaled NN inputs including the added observation noise'})
        ds['n_act'] = xr.DataArray(f32(y_eval[:, 0]), dims=('data_index',), attrs={'description': f'actual {output_str_lst[0]} (scaled)'})
        ds['r_act'] = xr.DataArray(f32(y_eval[:, 1]), dims=('data_index',), attrs={'description': f'actual {output_str_lst[1]} (scaled)'})
        ds['p_model'] = xr.DataArray(f32(p_model), dims=('data_index',), attrs={'description': 'model PDF at the true label (scaled units)'})
        for v, pre in [('single', ''), ('ens', 'ens_')]:
            if v not in res:
                continue
            r = res[v]
            desc = ' (ensemble)' if v == 'ens' else ''
            for o, lab in ((1, 'n'), (2, 'r')):
                ds[f'{lab}_{pre}centroid'] = xr.DataArray(f32(r[f'mean{o}']), dims=('data_index',), attrs={'description': f'mean of {output_str_lst[o-1]} marginal (scaled){desc}'})
                ds[f'{lab}2_{pre}centroid'] = xr.DataArray(f32(r[f'second{o}']), dims=('data_index',), attrs={'description': f'second moment of {output_str_lst[o-1]} marginal (scaled){desc}'})
                ds[f'{lab}_{pre}interval'] = xr.DataArray(f32(r[f'q{o}'][:, :npct]), dims=('data_index', 'percentiles'), attrs={'description': f'{output_str_lst[o-1]} at each percentile of the marginal CDF (scaled){desc}'})
                ds[f'{lab}_{pre}median'] = xr.DataArray(f32(r[f'q{o}'][:, npct]), dims=('data_index',), attrs={'description': f'median of {output_str_lst[o-1]} marginal (scaled){desc}'})
                ds[f'{lab}_{pre}pit'] = xr.DataArray(f32(r[f'pit{o}']), dims=('data_index',), attrs={'description': f'PIT: marginal CDF of {output_str_lst[o-1]} at the true value (uniform if calibrated){desc}'})
            ds[f'{pre}hpd_level'] = xr.DataArray(f32(r['hpd']), dims=('data_index',), attrs={'description': f'probability mass of the joint HPD region whose boundary passes through the true label (uniform if calibrated){desc}'})
        if ens_size > 0:
            ds['ens_std_width'] = xr.DataArray(ens_sigma.cpu().numpy().squeeze(), dims=('input_vars',), attrs={'description': 'standard deviation of ensemble perturbations (scaled inputs)'})
        ds.attrs.update({'model': model_str, 'eval_dataset': ec['eval_dataset'], 'eval_file': eval_file,
                         'noise_multiplier': k, 'base_noise_frac': base_frac.tolist(), 'noise_ref_model': ec.get('noise_ref_model') or '', 'noise_seed': ec.get('noise_seed', 2027),
                         'sample_stride': stride, 'ensemble_size': ens_size, 'ensemble_width': ec.get('ensemble_width', 0.0),
                         'inputs': ', '.join(input_str_lst), 'outputs': ', '.join(output_str_lst),
                         'y_gain': np.reshape(y_scaler.gain, (-1,)).tolist(), 'y_bias': np.reshape(y_scaler.bias, (-1,)).tolist(),
                         'note': 'scaled labels y relate to physical values by ln(value) = y*y_gain + y_bias',
                         'file_creation_date': current_time_str})
        fname = os.path.join(ec['save_path'], f"full_aggregate_analysis_{model_str}_{ec['eval_dataset']}_noise{k:g}x.nc")
        ds.to_netcdf(fname)
        print(f'saved {fname}')

        summaries.append(summarize(res['single'], ln_gain, levels, percentiles))
        print_summary(summaries[-1], k, output_str_lst, levels)
        if ens_size > 0:
            ens_summaries.append(summarize(res['ens'], ln_gain, levels, percentiles))
            print_summary(ens_summaries[-1], k, output_str_lst, levels, prefix='ENSEMBLE ')

    # ---- calibration summary vs noise multiplier ----
    dims_o = ('noise_multiplier', 'output')
    dims_ol = ('noise_multiplier', 'output', 'coverage_level')
    sds = xr.Dataset(coords={'noise_multiplier': list(ec['noise_multipliers']), 'output': output_str_lst,
                             'coverage_level': levels})
    descriptions = {
        'coverage': (dims_ol, 'fraction of true values inside the nominal central interval of the marginal (calibrated: = coverage_level)'),
        'interval_width_factor': (dims_ol, 'median ratio upper/lower bound of the nominal central interval in physical units'),
        'median_bias_factor': (dims_o, 'median over samples of truth / predicted median (>1: model underestimates)'),
        'median_abs_error_factor': (dims_o, 'median over samples of max(truth/pred, pred/truth) using the predicted median'),
        'spread_factor': (dims_o, 'std of Phi^-1(PIT): 1 calibrated, >1 predicted spread too narrow, <1 too wide'),
        'z_mean': (dims_o, 'mean of Phi^-1(PIT): bias in units of the predicted spread (>0: model biased low)'),
        'pit_mean_offset': (dims_o, 'mean(PIT) - 0.5 (>0: model biased low)'),
        'pit_var_ratio': (dims_o, '12 var(PIT): 1 calibrated, >1 overconfident'),
        'pit_ks': (dims_o, 'max |ECDF(PIT) - uniform|'),
        'hpd_coverage': (('noise_multiplier', 'coverage_level'), 'fraction of true labels inside the nominal joint highest density region (calibrated: = coverage_level)'),
        'hpd_ks': (('noise_multiplier',), 'max |ECDF(HPD level) - uniform|'),
    }
    for pre, summ_lst in [('', summaries), ('ens_', ens_summaries)]:
        if not summ_lst:
            continue
        for name, (dims, desc) in descriptions.items():
            sds[pre+name] = xr.DataArray(np.stack([s[name] for s in summ_lst]), dims=dims, attrs={'description': desc})
    sds.attrs.update({'model': model_str, 'eval_dataset': ec['eval_dataset'], 'eval_file': eval_file,
                      'n_samples': n_samp, 'sample_stride': stride, 'base_noise_frac': base_frac.tolist(), 'noise_ref_model': ec.get('noise_ref_model') or '',
                      'noise_seed': ec.get('noise_seed', 2027), 'inputs': ', '.join(input_str_lst),
                      'file_creation_date': current_time_str})
    fname = os.path.join(ec['save_path'], f"calibration_summary_{model_str}_{ec['eval_dataset']}.nc")
    sds.to_netcdf(fname)
    print(f'saved {fname}')

    # ---- histogram data (train + valid + test), once per model ----
    if ec.get('save_histogram_data', False):
        in_lst, lab_lst = [], []
        for key in ['data', 'valid_data', 'test_data']:
            f = os.path.join(conf['data'][f'{key}_path'] if key != 'data' else conf['data']['data_path'],
                             conf['data'][f'{key}_file'])
            xi, yl, _, _, _ = data.build_training_array(xr.open_dataset(f), conf)
            in_lst.append(x_scaler.scale(np.log(xi.values)))
            lab_lst.append(y_scaler.scale(np.log(yl.values)))
        hds = xr.Dataset({
            'hist_in_data': xr.DataArray(np.concatenate(in_lst).astype(np.float32), dims=('total_data_points', 'input_vars'),
                                         attrs={'description': 'all NN input variables across train, validation and test datasets (scaled, no noise)'}),
            'hist_out_label': xr.DataArray(np.concatenate(lab_lst).astype(np.float32), dims=('total_data_points', 'output_vars'),
                                           attrs={'description': 'all NN output labels across train, validation and test datasets (scaled)'})},
            coords={'input_vars': input_str_lst, 'output_vars': output_str_lst},
            attrs={'model': model_str, 'file_creation_date': current_time_str})
        fname = os.path.join(ec['save_path'], f'histogram_data_{model_str}.nc')
        hds.to_netcdf(fname)
        print(f'saved {fname}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate PolyPDF models and their calibration vs observation noise')
    parser.add_argument('-c', dest='config', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                   'eval_config', 'evaluate_model.yml'))
    parser.add_argument('-m', '--models', nargs='+', default=None,
                        help='model timestamps to evaluate (overrides models in the config), '
                             'e.g. to run one model per job in parallel')
    parser.add_argument('--noise-ref-model', default=None,
                        help='take the observation noise (train_noise_frac) from this model, '
                             'e.g. the matching noise-trained model when evaluating a zero-noise model')
    parser.add_argument('--clean-ensemble', action='store_true',
                        help='input-uncertainty ensemble on clean inputs (spread analysis only, no calibration summary); '
                             'writes ensemble_analysis_<model>_<dataset>_ens<k>x.nc')
    parser.add_argument('--ensemble-size', type=int, default=None, help='ensemble members (clean ensemble default 25)')
    parser.add_argument('--sample-stride', type=int, default=None,
                        help='keep every Nth sample (overrides the config); use N coprime with 28 (e.g. 29)')
    args = parser.parse_args()
    with open(args.config) as f:
        ec = yaml.safe_load(f)
    if args.models:
        ec['models'] = args.models
    if args.noise_ref_model:
        ec['noise_ref_model'] = args.noise_ref_model
    if args.clean_ensemble:
        ec['clean_ensemble'] = True
        ec['ensemble_size'] = args.ensemble_size or 25
    elif args.ensemble_size is not None:
        ec['ensemble_size'] = args.ensemble_size
    if args.sample_stride is not None:
        ec['sample_stride'] = args.sample_stride

    is_cuda = torch.cuda.is_available()
    device = torch.device(torch.cuda.current_device()) if is_cuda else torch.device('cpu')
    if is_cuda:
        torch.backends.cudnn.benchmark = True
    print(f'Preparing to use device {device}')

    for model_str in ec['models']:
        evaluate_model(model_str, ec, device)
