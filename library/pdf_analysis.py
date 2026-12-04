"""
Utilities for analyzing 2D PDFs output by PolyPDF_dense_net.output_pdf on the
uniform grid x_int (the same axis for both outputs).

pdf tensors have shape (B, n, n): dim 1 is output 1 (e.g. number concentration)
and dim 2 is output 2 (e.g. effective radius), matching output_cols order.

All integrals use trapezoid weights on the uniform grid and every result is
normalized by the PDF mass on that grid, so CDFs run exactly from 0 to 1 and
moments are proper expectations even when the model was normalized with a
different quadrature (e.g. Gauss-Legendre) than the analysis grid.
"""

import torch


def trapezoid_weights(x):
    """
    trapezoid integration weights for a uniform 1D grid x (n,)
    """
    dx = x[1] - x[0]
    w = torch.full_like(x, 1.0) * dx
    w[0] = w[0] / 2
    w[-1] = w[-1] / 2
    return w


def marginal_densities(pdf, x):
    """
    marginal densities of a 2D PDF on the uniform grid x.

    pdf: (B, n, n)
    x: (n,)
    returns (m1, m2), each (B, n), normalized to unit mass under trapezoid
        integration on x.  m1 is the marginal of output 1 (dim 1) and m2 the
        marginal of output 2 (dim 2).
    """
    w = trapezoid_weights(x)
    m1 = torch.sum(pdf * w.reshape(1, 1, -1), dim=2)
    m2 = torch.sum(pdf * w.reshape(1, -1, 1), dim=1)
    m1 = m1 / torch.sum(m1 * w, dim=1, keepdim=True)
    m2 = m2 / torch.sum(m2 * w, dim=1, keepdim=True)
    return m1, m2


def cdf_from_density(m, x):
    """
    cumulative distribution at the grid nodes x for 1D densities m (B, n)
    using cumulative trapezoid integration, normalized so cdf[:, 0] = 0 and
    cdf[:, -1] = 1 exactly.
    """
    dx = x[1] - x[0]
    inc = 0.5 * (m[:, 1:] + m[:, :-1]) * dx
    cdf = torch.cat([torch.zeros_like(m[:, :1]), torch.cumsum(inc, dim=1)], dim=1)
    return cdf / cdf[:, -1:]


def marginal_cdfs(pdf, x):
    """
    marginal CDFs of a 2D PDF on the uniform grid x.
    returns (cdf1, cdf2), each (B, n) for output 1 and output 2.
    """
    m1, m2 = marginal_densities(pdf, x)
    return cdf_from_density(m1, x), cdf_from_density(m2, x)


def marginal_moments(pdf, x):
    """
    first and second moments of each marginal (in the scaled units of x).
    returns dict with keys 'mean1', 'mean2', 'second1', 'second2', each (B,)
    """
    w = trapezoid_weights(x)
    m1, m2 = marginal_densities(pdf, x)
    xw = (x * w).reshape(1, -1)
    x2w = (x**2 * w).reshape(1, -1)
    return {'mean1': torch.sum(m1 * xw, dim=1), 'second1': torch.sum(m1 * x2w, dim=1),
            'mean2': torch.sum(m2 * xw, dim=1), 'second2': torch.sum(m2 * x2w, dim=1)}


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def cdf_at(cdf, x, y):
    """
    evaluate CDFs (B, n) tabulated on the uniform grid x (n,) at points y (B,)
    by linear interpolation.  Points outside the grid give 0 or 1.
    For calibration this is the probability integral transform (PIT)
    u = F(y_true); for a calibrated model u ~ Uniform(0, 1).
    """
    n = x.shape[0]
    pos = torch.clamp((y - x[0]) / (x[1] - x[0]), 0, n - 1)
    i0 = torch.clamp(torch.floor(pos).long(), 0, n - 2)
    frac = (pos - i0).unsqueeze(1)
    c0 = torch.gather(cdf, 1, i0.unsqueeze(1))
    c1 = torch.gather(cdf, 1, (i0 + 1).unsqueeze(1))
    return (c0 * (1 - frac) + c1 * frac).squeeze(1)


def hpd_level(pdf, x, density_at_truth):
    """
    joint (2D) calibration statistic: the probability mass of the region where
    the PDF exceeds its value at the true label, i.e. the smallest highest
    posterior density (HPD) region that contains the truth.  For a calibrated
    model it is ~ Uniform(0, 1); the fraction of samples with level <= c is the
    coverage of the nominal c HPD region.

    pdf: (B, n, n) on the uniform grid x
    density_at_truth: (B,) model density at the true label (same normalization
        as pdf, e.g. from PolyPDF_dense_net.fpdf)
    """
    w = trapezoid_weights(x)
    mass = pdf * (w.reshape(1, -1, 1) * w.reshape(1, 1, -1))
    total = torch.sum(mass, dim=(1, 2))
    above = torch.sum(mass * (pdf > density_at_truth.reshape(-1, 1, 1)), dim=(1, 2))
    return above / total


def calibration_metrics(pit, levels):
    """
    calibration statistics from PIT values u = F(y_true) of one output.

    pit: np.ndarray (N,)
    levels: nominal central-interval probabilities, e.g. [0.6, 0.8, 0.9, 0.98]

    returns dict
        coverage: fraction of truths inside each nominal central interval
            [(1-c)/2, (1+c)/2] (calibrated: equal to the nominal level)
        pit_mean_offset: mean(u) - 0.5.  > 0: truth tends to lie above the
            predicted distribution (model biased low); < 0: biased high.
        z_mean: mean of z = Phi^-1(u).  Bias in units of predicted spread.
        spread_factor: std(z).  1 = calibrated, > 1 = intervals too narrow
            (overconfident) by roughly this factor, < 1 = too wide.
        pit_var_ratio: 12 var(u) (1 = calibrated, > 1 overconfident)
        pit_ks: max |ECDF(u) - u|, distance of the PIT distribution from uniform
    """
    import numpy as np
    from scipy.special import ndtri
    pit = np.asarray(pit, dtype=np.float64)
    pit = pit[np.isfinite(pit)]
    z = ndtri(np.clip(pit, 1e-6, 1 - 1e-6))
    u_sorted = np.sort(pit)
    n = u_sorted.size
    ecdf_hi = np.arange(1, n + 1) / n
    ecdf_lo = np.arange(0, n) / n
    return {
        'coverage': np.array([np.mean(np.abs(pit - 0.5) <= c / 2) for c in levels]),
        'pit_mean_offset': np.mean(pit) - 0.5,
        'z_mean': np.mean(z),
        'spread_factor': np.std(z),
        'pit_var_ratio': 12 * np.var(pit),
        'pit_ks': max(np.max(ecdf_hi - u_sorted), np.max(u_sorted - ecdf_lo)),
    }


def hpd_coverage(hpd, levels):
    """
    fraction of samples whose truth lies inside the nominal HPD region for each
    level (calibrated: equal to the nominal level) and the KS distance of the
    HPD levels from uniform.
    """
    import numpy as np
    hpd = np.asarray(hpd, dtype=np.float64)
    hpd = hpd[np.isfinite(hpd)]
    h_sorted = np.sort(hpd)
    n = h_sorted.size
    ks = max(np.max(np.arange(1, n + 1) / n - h_sorted), np.max(h_sorted - np.arange(0, n) / n))
    return np.array([np.mean(hpd <= c) for c in levels]), ks
