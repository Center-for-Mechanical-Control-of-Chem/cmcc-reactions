from McUtils.Data import UnitsData
import McUtils.Plots as plt
import McUtils.Zachary as zach
import McUtils.Devutils as dev
import McUtils.Numputils as nput
from . import reaction_data_analysis as rda
import numpy as np
import scipy.optimize
import itertools
from Psience.Molecools import Molecule


def ryan_deriv(data_dict, order=2, return_min=True, **fd_opts):
    derivs = zach.finite_difference(
        np.asanyarray(data_dict['q']),
        np.asanyarray(data_dict['E']),
        order=order,
        **fd_opts)
    norm = np.linalg.norm(data_dict['dX_dq'], axis=-1)
    derivs = derivs / (norm**order)
    if return_min:
        min_pos = np.argmin(data_dict['E'])
        return derivs[min_pos]
    else:
        return derivs
def ryan_gamma(data_dict, **fd_opts):
    return (
        1/ryan_deriv(data_dict['reactant'], **fd_opts)
        - 1/ryan_deriv(data_dict['ts'], **fd_opts)
    )
def ryan_gammas(gamma_data, **fd_opts):
    all_dat = {}
    for k1,v in gamma_data.items():
        subdat = {}
        for k2,d in v.items():
            try:
                g = ryan_gamma(d)
            except:
                # print(k1, k2)
                ...
            else:
                subdat[k2] = g
        all_dat[k1] = subdat
    return all_dat

def get_cscan_mask(rs_data, correct_wrap_around=True, sort=True):
    er_0 = np.array(rs_data['E'])
    qr_0 = np.array(rs_data['q'])
    mask_r = ~np.isnan(er_0)
    er_0 = er_0[mask_r]
    qr_0 = qr_0[mask_r]
    min_pos_r = np.argmin(er_0)
    if correct_wrap_around:
        q_diffs = np.diff(qr_0)
        for _ in range(len(qr_0)): # max flips
            wrap_mask = np.where(np.abs(q_diffs) > 180)[0]
            if len(wrap_mask) == 0: break
            qr_0[wrap_mask+1,] = qr_0[wrap_mask+1,] + np.sign(qr_0[wrap_mask,]) * 360
            q_diffs = np.diff(qr_0)

    if sort:
        # dedupe as well
        _, ord = np.unique(np.round(qr_0, 8), return_index=True)
        # ord = np.argsort(qr_0)
        er_0 = er_0[ord,]
        qr_0 = qr_0[ord,]
        min_pos_r = np.argmin(er_0)
    else:
        ord = None

    return er_0, qr_0, mask_r, min_pos_r, ord

def get_cscan_normalization(rs_data, mask_r, ord_r, min_pos_r):
    normd_r = np.array(rs_data['dX_dq'])[mask_r]
    if ord_r is not None:
        normd_r = normd_r[ord_r,]
    return np.linalg.norm(normd_r, axis=-1)[min_pos_r]

def interpolate_qr_data(qr, er, qqr, interpolation_type=None, norm=None, conv=None):
    if conv is not None:
        er = er / conv
    if interpolation_type is None:
        de = er[0] - er[-1]
        if np.abs(de) > 100 * UnitsData.convert("Wavenumbers", "Kilocalories/Mole"):
            interpolation_type = 'morse'
        else:
            interpolation_type = 'cubic'

    if norm is not None:
        qr = qr / norm
        qqr = qqr / norm

    if interpolation_type == 'morse':
        min_pos = np.argmin(er)
        q_min = qr[min_pos]
        def morse(a, b, x, q_min=q_min):
            return b * (1 - np.exp(-a*(x-q_min)))**2
        def residual_func(params, x, y):
            return morse(*params, x) - y
        result = scipy.optimize.least_squares(residual_func,
                                              (.1, np.max([er[0], er[-1]]) - er[min_pos]),
                                              args=(qr, er))
        # plt.Plot(qr, er).show()
        er = morse(.1, np.max([er[0], er[-1]]) - er[min_pos], qqr)
        # plt.Plot(qqr, er).show()
        er = morse(*result.x, qqr)
        # plt.Plot(qqr, er).show()
        # raise Exception(...)
        # print(qqr, er)
    else:
        try:
            er = zach.Interpolator(qr, er)(qqr)
        except:
            print(qr, er)
            raise
    if norm is not None:
        qqr = qqr * norm
    if conv is not None:
        er = er * conv
    return qqr, er


def get_norm_shifted_scan_data(
        qr, er, norm_r, qt, et, norm_t,
        energy_units, length_units, interpolation_points,
        interpolation_type
):
    conv = UnitsData.convert('Hartrees', energy_units)
    conv_l = UnitsData.convert('Angstroms', length_units)
    (qr, er), (qt, et) = (qr * norm_r * conv_l, er * conv), (qt * norm_t * conv_l, et * conv)
    if interpolation_points is not None:
        qr, er = interpolate_qr_data(qr, er,
                                     np.linspace(np.min(qr), np.max(qr), interpolation_points),
                                     interpolation_type=interpolation_type,
                                     norm=norm_r * conv_l,
                                     conv=conv)

        qt, et = interpolate_qr_data(qt, et,
                                     np.linspace(np.min(qt), np.max(qt), interpolation_points),
                                     interpolation_type=interpolation_type,
                                     norm=norm_t * conv_l,
                                     conv=conv)
    return (qr, er), (qt, et)

def get_norm_shifted_scan_results(
        qr, er, norm_r, mask_r, min_r,
        qt, et, norm_t, mask_t, min_t,
        energy_units, length_units, interpolation_points,
        shift_curves, return_baselines, return_had_nans,
        interpolation_type
):
    conv = UnitsData.convert('Hartrees', energy_units)
    (qr, er), (qt, et) = get_norm_shifted_scan_data(qr, er, norm_r, qt, et, norm_t,
                                                    energy_units, length_units, interpolation_points,
                                                    interpolation_type)
    if not shift_curves or dev.str_is(shift_curves, 'coords'):
        er = er
        et = et + (min_t - min_r) * conv
    res = (qr, er), (qt, et)
    if return_baselines:
        res = (res, (0, (min_t - min_r) * conv))
    if return_had_nans:
        res = (res, (np.sum(~mask_r), np.sum(~mask_t)))
    return res

def get_coords_from_scan_results(rs_data, mask_r, ord_r, ts_data, mask_t, ord_t):
    c = np.array(rs_data['xyz'])
    c = c.reshape(-1, c.shape[-1] // 3, 3) / UnitsData.bohr_to_angstroms
    c = c[mask_r]
    if ord_r is not None:
        c = c[ord_r,]

    c_t = np.array(ts_data['xyz'])
    c_t = c_t.reshape(-1, c_t.shape[-1] // 3, 3) / UnitsData.bohr_to_angstroms
    c_t = c_t[mask_t]
    if ord_t is not None:
        c_t = c_t[ord_t,]
    return c, c_t

def get_gamma_force_data(data_dict, energy_units='Kilocalories/Mole', length_units='Angstroms',
                         interpolation_points=None, return_had_nans=False, shift_curves=True,
                         return_baselines=False, load_coords=False, interpolation_type=None,
                         normalize=True):
    ts_data = data_dict['ts']
    rs_data = data_dict['reactant']

    er_0, qr_0, mask_r, min_pos_r, ord_r = get_cscan_mask(rs_data)
    qr = np.array(qr_0) - qr_0[min_pos_r]

    et_0, qt_0, mask_t, min_pos_t, ord_t = get_cscan_mask(ts_data)
    shift_coords = (
                           dev.str_is(shift_curves, 'coords')
                           or (not isinstance(shift_curves, str) and shift_curves)
    )
    qt = np.array(qt_0) - (qt_0[min_pos_t] if shift_coords else qr_0[min_pos_r])

    if normalize:
        norm_r = get_cscan_normalization(rs_data, mask_r, ord_r, min_pos_r)
        norm_t = get_cscan_normalization(ts_data, mask_t, ord_t, min_pos_t)
    else:
        norm_r = 1
        norm_t = 1

    er = np.array(er_0) - er_0[min_pos_r]
    et = np.array(et_0) - et_0[min_pos_t]

    res = get_norm_shifted_scan_results(
        qr, er, norm_r, mask_r, er_0[min_pos_r],
        qt, et, norm_t, mask_t, et_0[min_pos_t],
        energy_units, length_units, interpolation_points,
        shift_curves, return_baselines, return_had_nans,
        interpolation_type
    )
    if load_coords:
        return res, get_coords_from_scan_results(rs_data, mask_r, ord_r, ts_data, mask_t, ord_t)
    else:
        return res

def find_insertion_spot(energies, forces, magnitude):
    min_pos = np.argmin(energies)
    search_plus = forces[min_pos + 1] > 0 and magnitude > 0
    m = magnitude
    if search_plus:
        for j, f in enumerate(forces[min_pos + 1:-1]):
            if f > m:
                j = min_pos + j
                c = forces[j + 1] - forces[j]
                s = (m - forces[j]) / c
                break
        else:
            j = len(forces) - 1
            c = forces[-1] - forces[-2]
            s = (m - forces[-1]) / c
    else:
        for j, f in enumerate(reversed(forces[:min_pos])):
            if f < m:
                j = min_pos - j - 1
                c = forces[j + 1] - forces[j]
                s = (m - forces[j]) / c
                break
        else:
            j = -1
            c = forces[0] - forces[1]
            s = (m - forces[0]) / c
    return j, s


def interp_solve_energies(j, s, e):
    if j < 0:
        return e[0] + (e[0] - e[1]) * s
    elif j == len(e) - 1:
        return e[-1] + (e[-1] - e[-2]) * s
    else:
        return e[j] + (e[j + 1] - e[j]) * s


def solve_for_force_from_data(
        qres, magnitude, energy_units='Picojoules', length_units='Meters',
        target_energy_units='Kilocalories/Mole',
        target_length_units='Angstroms',
        return_barriers=False,
        return_had_nans=False
):
    if return_had_nans:
        qres, nan_data = qres
    else:
        nan_data = None

    if return_barriers:
        qres, baselines = qres
    else:
        baselines = None

    (qr, er), (qt, et) = qres

    fr = np.gradient(er, qr)
    ft = np.gradient(et, qt)
    # search for insertion point
    jr, sr = find_insertion_spot(er, fr, magnitude)
    jt, st = find_insertion_spot(et, ft, magnitude)

    se_r = interp_solve_energies(jr, sr, er)
    se_t = interp_solve_energies(jt, st, et)
    sq_r = interp_solve_energies(jr, sr, qr)
    sq_t = interp_solve_energies(jt, st, qt)

    conv_e = UnitsData.convert(energy_units, target_energy_units)
    conv_l = UnitsData.convert(length_units, target_length_units)

    res = (se_r * conv_e, sq_r * conv_l, jr, sr), (se_t * conv_e, sq_t * conv_l, jr, sr)
    if return_barriers:
        res = (res, (baselines[0] * conv_e, baselines[1] * conv_e))
    if return_had_nans:
        res = (res, nan_data)
    return res

def solve_for_force(data_dict, magnitude, energy_units='Picojoules', length_units='Meters',
                    target_energy_units='Kilocalories/Mole',
                    target_length_units='Angstroms',
                    interpolation_points=None,
                    interpolation_type=None,
                    return_barriers=False,
                    shift_curves=True,
                    return_had_nans=False):
    qres = get_gamma_force_data(data_dict, energy_units=energy_units, length_units=length_units,
                                shift_curves=shift_curves,
                                interpolation_type=interpolation_type,
                                interpolation_points=interpolation_points,
                                return_baselines=return_barriers,
                                return_had_nans=return_had_nans)
    return solve_for_force_from_data(
        qres, magnitude, energy_units=energy_units, length_units=length_units,
        target_energy_units=target_energy_units,
        target_length_units=target_length_units,
        return_barriers=return_barriers,
        return_had_nans=return_had_nans
    )

def plot_gamma_comp(data_dict,
                    energy_units='Kilocalories/Mole',
                    length_units='Angstroms',
                    energy_label=None,
                    interpolation_points=None,
                    length_label=r'$\AA$',
                    shift_curves=True,
                    **opts):

    (qr, er), (qt, et) = get_gamma_force_data(data_dict,
                                              interpolation_points=interpolation_points,
                                              energy_units=energy_units, length_units=length_units,
                                              shift_curves=shift_curves)

    if energy_label is None:
        if energy_units == 'Kilocalories/Mole':
            energy_label = 'kcal/mol'
        elif energy_units == 'Hartrees':
            energy_label = 'Eh'
        else:
            energy_label = energy_units

    f1 = plt.Plot(qr, er,
                  label='R',
                  **(
                      dict(plot_legend=True,
                           legend_style={'frameon': False, 'fontsize': 13},
                           axes_labels=[f"X ({length_label})",
                                        f"E ({energy_label})"]
                           ) | opts
                  )
                  )
    plt.Plot(qt, et, label='TS', figure=f1)
    return f1

def plot_gamma_force_points_from_fps(
        force_points,
        figure=None,
        colors=None,
        **opts):
    if colors is None:
        colors = plt.prep_color(palette='default', index=[0, 1])
    figure = plt.ScatterPlot(
        [force_points[0][1]],
        [force_points[0][0]],
        figure=figure,
        color=colors[0],
        **opts
    )
    plt.ScatterPlot(
        [force_points[1][1]],
        [force_points[1][0]],
        figure=figure,
        color=colors[1],
        **opts
    )
    return figure

def plot_gamma_force_points(data_dict,
                            magnitude,
                            energy_units='Picojoules',
                            length_units='Meters',
                            target_energy_units='Kilocalories/Mole',
                            target_length_units='Angstroms',
                            interpolation_points=None,
                            shift_curves=True,
                            figure=None,
                            colors=None,
                            **opts):
    force_points = solve_for_force(data_dict, magnitude, interpolation_points=interpolation_points,
                                   energy_units=energy_units,
                                   length_units=length_units,
                                   target_energy_units=target_energy_units,
                                   target_length_units=target_length_units,
                                   shift_curves=shift_curves
                                   )
    return plot_gamma_force_points_from_fps(
        force_points,
        figure=figure,
        colors=colors,
        **opts
    )

def plot_scan_force_coordinate_data_from_generator(generator, reaction_iter, verbose=True, mags=[50],
                                                   plot_hist=False,
                                                   scatter_styles=None,
                                                   interpolation_points=101,
                                                   interpolation_type=None,
                                                   scatter_max=.5,
                                                   hist_max=.3,
                                                   hist_styles=None,
                                                   plot_scatter_baseline=True
                                                   ):
    fig_hist = None
    fig_scatter = None
    hist_data = []
    # scatter_data = []
    # cmap = plt.ColorPalette(plt.prep_color(palette='default', index=[0, 1, 2])).as_colormap()
    npts = interpolation_points
    if scatter_styles is None:
        scatter_styles = {}
    for i, mag in enumerate(mags):
        all_barriers_p = {}
        all_barriers_n = {}
        for r, k in reaction_iter:
            try:
                res_p, (nan_r, nan_t) = generator(r, k, mag,
                                                  interpolation_points=npts,
                                                  interpolation_type=interpolation_type,
                                                  return_barriers=True,
                                                  return_had_nans=True)
                all_barriers_p[(r, k)] = res_p
                res_m, _ = generator(r, k, -mag,
                                     interpolation_points=npts,
                                     interpolation_type=interpolation_type,
                                     return_barriers=True,
                                     return_had_nans=True)
                all_barriers_n[(r, k)] = res_m
                if verbose and (nan_r or nan_t):
                    print(r, k, "had nans", nan_r, nan_t)
            except:
                print(r, k)
                raise
        good_data = [
            v[1][-2] < npts - 1 and v[0][-2] < npts - 1
            and v[1][-2] > -1 and v[0][-2] > -1
            for v,b in itertools.chain(all_barriers_p.values(), all_barriers_n.values())
        ]
        subdata = np.array([
            (v[1][0] - v[0][0])
            for v,b in itertools.chain(all_barriers_p.values(), all_barriers_n.values())
        ])
        mask = good_data
        # n_mid = npts // 2
        subbarrier = np.array([
            b[1] - b[0]
            for v,b in itertools.chain(all_barriers_p.values(), all_barriers_n.values())
        ])
        # subbarrier = np.concatenate([b0, b0])

        mask = mask & (np.abs(subdata) < scatter_max)
        subbarrier = subbarrier[mask]
        subdata2 = subdata[mask]
        btypes = np.array([
            0 if k.startswith('bond') else
            1 if k.startswith('angle') else
            2
            for r, k in reaction_iter
        ])
        btypes = np.concatenate([btypes, btypes], axis=0)[mask]
        mask = mask & (np.abs(subdata) < hist_max)
        subdata = subdata[mask]
        if plot_hist:
            if hist_styles is None:
                hist_styles = {}
            fig_hist = plt.HistogramPlot(
                subdata,
                ** (dict(
                    bins=100,
                    figure=fig_hist,
                    image_size=[440, 330],
                    axes_labels=[r'$\Delta\Delta E_a$ (kcal mol$^{-1}$)', 'N$_\text{occurence}$']
                ) | hist_styles)
            )
            hist_data.append(fig_hist)
        if i == 0:
            bits = []
            for j, label in [(2, 'Dihedral'), (1, 'Angle'), (0, 'Bond')]:
                mm = btypes == j
                bits.append(subbarrier[mm])
                fig_scatter = plt.ScatterPlot(bits[-1],
                                              subdata2[mm],
                                              figure=fig_scatter,
                                              label=f'{label} ({np.sum(mm):.0f})',
                                              **(dict(
                                                  color=rda.COLOR_PALETTE[2-j],
                                                  plot_legend=True,
                                                  legend_style={'frameon': False, 'fontsize': 12,
                                                                'loc': 'upper right',
                                                                'ncol':1,
                                                                'handletextpad':.05,
                                                                'columnspacing':.1,
                                                                'bbox_to_anchor': [1.02, 1.05]
                                                                },
                                                  image_size=[440, 350],
                                                  axes_labels=[
                                                      # r'$\Delta E^{\ddagger}_\text{n.f.}$ (kcal mol$^{-1}$)',
                                                      r'$\Delta E^{\ddagger} \ \left[\vec{F}=0\right]$ (kcal mol$^{-1}$)',
                                                      r'$\Delta \Delta E^{\ddagger} \ \left[\vec{F}=\vec{F}_\text{ext}\right]$ (kcal mol$^{-1}$)',
                                                      # r'$\Delta \Delta E^{\ddagger}_\text{mech.}$ (kcal mol$^{-1}$)'
                                                  ]
                                              ) | scatter_styles)
                                              )
            if plot_scatter_baseline:
                b_all = np.concatenate(bits)
                x, X = np.min(b_all), np.max(b_all)
                x = x - (X - x) * .05
                X = X + (X - x) * .05
                plt.Plot([x, X], [0, 0], figure=fig_scatter, linestyle='dashed', color='gray',
                         zorder=-1000
                         )
                fig_scatter.plot_range = [(x, X), None]
    if plot_hist:
        return fig_scatter, fig_hist
    else:
        # fig_hist.savefig('figs/rigid_force_ryan_hist.svg')
        return fig_scatter  # .savefig('figs/coordinate_type_rigid_response.png', dpi=300)

def plot_scan_force_coordinate_data(gamma_data, reaction_iter, verbose=True, mags=[50],
                                    plot_hist=False,
                                    scatter_styles=None,
                                    interpolation_type=None,
                                    interpolation_points=101
                                    ):
    generator = lambda r, k, mag, **opts:solve_for_force(gamma_data[r][k], mag,
                                                         **(
                                                             opts|dict(interpolation_type='morse' if 'bond' in k else None)
                                                         ))
    return plot_scan_force_coordinate_data_from_generator(
        generator,
        reaction_iter,
        verbose=verbose, mags=mags,
        plot_hist=plot_hist,
        scatter_styles=scatter_styles,
        interpolation_points=interpolation_points,
        interpolation_type=interpolation_type
    )

def get_gamma_force_scan_data(fscan_data, cscan_data, energy_units='Kilocalories/Mole', length_units='Angstroms',
                         interpolation_points=None, interpolation_type=None, return_had_nans=False, shift_curves=True,
                         return_baselines=False, load_coords=False, normalize=True):
    ts_data = fscan_data['ts']
    rs_data = fscan_data['reactant']

    ts_norm_data = cscan_data['ts']
    rs_norm_data = cscan_data['reactant']

    er_0, qr_0, mask_r, min_pos_r, ord_r = get_cscan_mask(rs_data)
    qr = np.array(qr_0) - qr_0[min_pos_r]

    et_0, qt_0, mask_t, min_pos_t, ord_t = get_cscan_mask(ts_data)
    qt = np.array(qt_0) - (qt_0[min_pos_t] if shift_curves else qr_0[min_pos_r])

    er = np.array(er_0) - er_0[min_pos_r]
    et = np.array(et_0) - et_0[min_pos_t]

    if normalize:
        _, _, mask_rn, min_pos_rn, ord_rn = get_cscan_mask(rs_norm_data)
        norm_r = get_cscan_normalization(rs_norm_data, mask_rn, ord_rn, min_pos_rn)
        _, _, mask_tn, min_pos_tn, ord_tn = get_cscan_mask(ts_norm_data)
        norm_t = get_cscan_normalization(ts_norm_data, mask_tn, ord_tn, min_pos_tn)
    else:
        norm_r = 1
        norm_t = 1

    res = get_norm_shifted_scan_results(
        qr, er, norm_r, mask_r, er_0[min_pos_r],
        qt, et, norm_t, mask_t, et_0[min_pos_t],
        energy_units, length_units, interpolation_points,
        shift_curves, return_baselines, return_had_nans,
        interpolation_type
    )
    if load_coords:
        return res, get_coords_from_scan_results(rs_data, mask_r, ord_r, ts_data, mask_t, ord_t)
    else:
        return res

def solve_for_fscan_force(fscan_data, cscan_data, magnitude,
                          energy_units='Picojoules', length_units='Meters',
                          target_energy_units='Kilocalories/Mole',
                          target_length_units='Angstroms',
                          interpolation_points=None,
                          return_barriers=False,
                          shift_curves=True,
                          return_had_nans=False):
    qres = get_gamma_force_scan_data(fscan_data, cscan_data, energy_units=energy_units, length_units=length_units,
                                shift_curves=shift_curves,
                                interpolation_points=interpolation_points,
                                return_baselines=return_barriers,
                                return_had_nans=return_had_nans)
    if nput.is_numeric(magnitude):
        return solve_for_force_from_data(
            qres, magnitude, energy_units=energy_units, length_units=length_units,
            target_energy_units=target_energy_units,
            target_length_units=target_length_units,
            return_barriers=return_barriers,
            return_had_nans=return_had_nans
        )
    else:
        res = []
        nan_data = []
        barriers = []
        for i,mag in enumerate(magnitude):
            res.append(
                solve_for_force_from_data(
                    qres, mag, energy_units=energy_units, length_units=length_units,
                    target_energy_units=target_energy_units,
                    target_length_units=target_length_units,
                    return_barriers=return_barriers,
                    return_had_nans=return_had_nans
                )
            )
        if return_had_nans:
            _ = []
            for r,n in res:
                _.append(r)
                nan_data.append(n)
            res = _
        if return_barriers:
            _ = []
            for r,b in res:
                _.append(r)
                barriers.append(b)
            res = _
        if return_barriers:
            res = (res, barriers)
        if return_had_nans:
            res = (res, nan_data)
        return res

def plot_gamma_fcomp(fscan_data, cscan_data,
                     energy_units='Kilocalories/Mole',
                     length_units='Angstroms',
                     energy_label=None,
                     interpolation_points=None,
                     length_label=r'$\AA$',
                     labels=["R", "TS"],
                     shift_curves=True,
                     return_baselines=False,
                     **opts):

    qres = get_gamma_force_scan_data(fscan_data, cscan_data,
                                     interpolation_points=interpolation_points,
                                     energy_units=energy_units, length_units=length_units,
                                     shift_curves=shift_curves,
                                     return_baselines=return_baselines)
    if return_baselines:
        qres, baselines = qres
    else:
        baselines = None
    (qr, er), (qt, et) = qres

    if energy_label is None:
        if energy_units == 'Kilocalories/Mole':
            energy_label = 'kcal/mol'
        elif energy_units == 'Hartrees':
            energy_label = 'Eh'
        else:
            energy_label = energy_units

    f1 = plt.Plot(qr, er,
                  label=labels[0],
                  **(
                      dict(plot_legend=True,
                           legend_style={'frameon': False, 'fontsize': 13},
                           axes_labels=[f"X ({length_label})",
                                        f"E ({energy_label})"]
                           ) | opts
                  )
                  )
    plt.Plot(qt, et, label=labels[1], figure=f1)

    if return_baselines:
        return f1, baselines
    else:
        return f1

def plot_gamma_fscan_force_points(
        fscan_data, cscan_data,
        magnitude,
        energy_units='Picojoules',
        length_units='Meters',
        target_energy_units='Kilocalories/Mole',
        target_length_units='Angstroms',
        interpolation_points=None,
        shift_curves=True,
        figure=None,
        return_fps=False,
        **opts):
    force_points = solve_for_fscan_force(fscan_data, cscan_data, magnitude,
                                         interpolation_points=interpolation_points,
                                         energy_units=energy_units,
                                         length_units=length_units,
                                         target_energy_units=target_energy_units,
                                         target_length_units=target_length_units,
                                         shift_curves=shift_curves
                                         )
    fig = plot_gamma_force_points_from_fps(
        force_points,
        figure=figure,
        **opts
    )
    if return_fps:
        return fig, force_points
    else:
        return fig

def plot_fscan_force_coordinate_data(fscan_data, cscan_data, reaction_iter, verbose=True, mags=[50],
                                     plot_hist=False,
                                     scatter_styles=None,
                                     interpolation_points=101,
                                     **etc
                                     ):

    generator = lambda r, k, mag, **opts:solve_for_fscan_force(fscan_data[r][k], cscan_data[r][k], mag,
                                                               **(
                                                                         opts | dict(
                                                                     interpolation_type='morse' if 'bond' in k else None)
                                                                 ))
    return plot_scan_force_coordinate_data_from_generator(
        generator,
        reaction_iter,
        verbose=verbose, mags=mags,
        plot_hist=plot_hist,
        scatter_styles=scatter_styles,
        interpolation_points=interpolation_points,
        **etc
    )

def plot_stereopair_curves(fscan_data_1, cscan_data_1, fscan_data_2, cscan_data_2,
                           magnitude,
                           labels_1=[r"R$_\text{exo}$", r"TS$_\text{exo}$"],
                           labels_2=[r"R$_\text{endo}$", r"TS$_\text{endo}$"],
                           shift_curves='coords',
                           # colors_1=None,
                           # colors_2=None,
                           **opts):
    f0, baseline_1 = plot_gamma_fcomp(
        fscan_data_1,
        cscan_data_1,
        labels=labels_1,
        shift_curves=shift_curves,
        return_baselines=True,
        **opts
    )
    _, fps_1 = plot_gamma_fscan_force_points(
        fscan_data_1,
        cscan_data_1,
        magnitude,
        figure=f0,
        return_fps=True,
        shift_curves='coords'
    )
    _, baseline_2 = plot_gamma_fcomp(
        fscan_data_2,
        cscan_data_2,
        labels=labels_2,
        figure=f0,
        shift_curves=shift_curves,
        return_baselines=True,
        **opts
    )
    _, fps_2 = plot_gamma_fscan_force_points(
        fscan_data_2,
        cscan_data_2,
        magnitude,
        figure=f0,
        return_fps=True,
        shift_curves=shift_curves,
        colors=plt.prep_color(palette='default', index=[2, 3])
    )
    de = (
            fps_2[1][0] - fps_2[0][0]
    ) - (
            fps_1[1][0] - fps_1[0][0]
    )
    de_0 = (
                 baseline_2[1] - baseline_2[0]
         ) - (
                 baseline_1[1] - baseline_1[0]
         )
    f0.plot_label = fr'$\Delta \Delta E_a^\text{{mech./n.f.}}$ = {de:.3f} / {de_0:.3f} kcal mol$^{{-1}}$'
    return f0


def plot_force_barrier_scan(
        fscan_data, cscan_data, magnitudes,
        energy_units='Picojoules', length_units='Meters',
        target_energy_units='Kilocalories/Mole',
        target_length_units='Angstroms',
        interpolation_points=None,
        return_had_nans=False,
        remove_baseline=True,
        axes_labels=["Force (pN)", r"$\Delta E^{\ddagger}_\text{mech.}$"],
        **opts
):
    solved_force_points, barriers = solve_for_fscan_force(fscan_data, cscan_data, magnitudes,
                                          energy_units=energy_units,
                                          length_units=length_units,
                                          target_energy_units=target_energy_units,
                                          target_length_units=target_length_units,
                                          interpolation_points=interpolation_points,
                                          return_barriers=True,
                                          shift_curves=False,
                                          return_had_nans=return_had_nans)

    mech_barriers = np.array([
        fps_1[1][0] - fps_1[0][0]
        for fps_1 in solved_force_points
    ])
    if remove_baseline:
        baseline_1 = barriers[0]
        mech_barriers = mech_barriers - (baseline_1[1] - baseline_1[0])

    return plt.Plot(
        magnitudes,
        mech_barriers,
        axes_labels=axes_labels,
        **opts
    )

def plot_force_barrier_pair_data(
        fscan_data_1, cscan_data_1, fscan_data_2, cscan_data_2,
        magnitudes,
        labels=None,
        **opts):
    if labels is None:
        labels = [None, None]
    f0 = plot_force_barrier_scan(
        fscan_data_1, cscan_data_1,
        magnitudes,
        remove_baseline=False,
        label=labels[0],
        **(dict(padding=[[50, 0], [50, 30]]) | opts)
    )
    plot_force_barrier_scan(
        fscan_data_2, cscan_data_2,
        magnitudes,
        remove_baseline=False,
        figure=f0,
        label=labels[1],
        **(dict(padding=[[50, 0], [50, 30]]) | opts)
    )

    return f0


def plot_energy_scan_comparison(df, dc,
                                which='reactant',
                                atoms=None,
                                derivative=None, shift_curves=True, shift_baselines=True,
                                normalize=True,
                                dft_lot='M06-2X',
                                mlips={
                                    'AIMNet2-B97c-2025':'aimnet2:aimnet2-2025',
                                    r'AIMNet2-$\omega$B97-2025':'aimnet2:aimnet2',
                                    'AIMNet2-NSE':'aimnet2:aimnet2-nse'
                                }):
    if atoms is None:
        atoms = df['atoms']
    a = atoms
    e_data, (c_r, c_t) = get_gamma_force_scan_data(df, dc, load_coords=True, normalize=normalize)
    if which == 'reactant':
        cc = c_r
        q = e_data[0][0]
        e = e_data[0][1]
    else:
        cc = c_t
        q = e_data[1][0]
        e = e_data[1][1]
    e_mlips = {
        k:Molecule(a, cc[0], energy_evaluator=v, spin=1).calculate_energy(cc)
        for k,v in mlips.items()
    }
    if shift_baselines:
        e_mlips = {
            k:(v - np.min(v)) * UnitsData.convert("Hartrees", "Kilocalories/Mole")
            for k,v in e_mlips.items()
        }
    else:
        ref0 = np.min(df[which]['E'])
        e_mlips = {
            k:(v - ref0) * UnitsData.convert("Hartrees", "Kilocalories/Mole")
            for k,v in e_mlips.items()
        }

    if derivative:
        shift_curves = False
        e = zach.finite_difference(q, e, order=derivative, allow_irregular=True)
        e_mlips = {
            k: zach.finite_difference(q, v, order=derivative, allow_irregular=True)
            for k, v in e_mlips.items()
        }

    f0 = plt.Plot(
        q,
        e,
        label=dft_lot,
        plot_legend=True
    )
    for label, v in e_mlips.items():
        plt.Plot(
            q - (q[np.argmin(v)] if shift_curves else 0),
            v,
            figure=f0,
            label=label
        )

    return f0