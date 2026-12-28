#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate


# Edit this only when the run folders are not in the current directory.
BASE_DIR = '.'

H_SIM = 18.1536
H_EFF = 6.15
VAL_HC = 1239.8
ORBITALS_PER_ATOM = 1
ELECTRONS_PER_ATOM = 1

FONTSIZE_AXIS = 30
FONTSIZE_TICK = 24
FONTSIZE_LEGEND = 24
FONTSIZE_TITLE = 30

POSTER_DPI = 300
POSTER_FIGSIZE = (16, 12)
LINE_WIDTH = 2.5
LINE_ALPHA = 0.9

COND2D_VMIN = 0.0
COND2D_VMAX = 0.5

CORRECTIONS = ('rings_length', 'rings', 'length', 'uncorrected')
PLOT_NAMES = (
    'DOS',
    'DCCond',
    'OptCondfixedOmega',
    'OptCondfixedMu',
    'OptCondMultiMu',
    'Epsilon',
    'RefIndex',
    'RefIndexWavelength',
    'OptCond2D',
)

# The correction alternatives are ordered so rings_length is matched before rings.
RUN_FOLDER_RE = re.compile(
    r'^(?P<model>.+?)_'
    r'(?P<correction>rings_length|rings|length|uncorrected)_'
    r'(?P<structure>.+)_ndup(?P<ndup>\d+)'
    r'(?:_seed(?P<seed>\d+))?$'
)

DOS_FILE_RE = re.compile(
    r'^meanSpectralOp1aGrKPM_M(?P<mcheb>\d+)_state.*JACKSON\.dat$'
)


@dataclass(frozen=True)
class RunInfo:
    name: str
    path: Path
    model: str
    correction: str
    structure: str
    ndup: int
    seed: int | None
    parameters: dict[str, str] = field(default_factory=dict, compare=False, hash=False)

    @property
    def averaged(self) -> bool:
        return self.seed is None

    @property
    def group_name(self) -> str:
        return f'{self.model}_{self.correction}_{self.structure}_ndup{self.ndup}'


@dataclass
class RunData:
    info: RunInfo
    Egrid: np.ndarray
    OmegaGrid: np.ndarray
    Cond: np.ndarray
    Eps: np.ndarray
    dos: np.ndarray | None
    dos_path: Path | None
    kubo: np.ndarray | None
    kubo_path: Path | None


# -----------------------------------------------------------------------------
# Folder discovery and data loading
# -----------------------------------------------------------------------------


def _read_parameters(path: Path) -> dict[str, str]:
    parameters: dict[str, str] = {}
    if not path.is_file():
        return parameters

    for raw_line in path.read_text(errors='replace').splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        parameters[key.strip()] = value.strip()
    return parameters


def _parse_run_folder(path: Path) -> RunInfo | None:
    match = RUN_FOLDER_RE.fullmatch(path.name)
    if match is None or not path.is_dir():
        return None

    seed_text = match.group('seed')
    return RunInfo(
        name=path.name,
        path=path,
        model=match.group('model'),
        correction=match.group('correction'),
        structure=match.group('structure'),
        ndup=int(match.group('ndup')),
        seed=None if seed_text is None else int(seed_text),
        parameters=_read_parameters(path / 'run_parameters.txt'),
    )


def discover_runs(base_dir: Path) -> list[RunInfo]:
    if not base_dir.is_dir():
        raise FileNotFoundError(f'Base directory does not exist: {base_dir}')

    runs: list[RunInfo] = []
    for path in sorted(base_dir.iterdir()):
        info = _parse_run_folder(path)
        if info is not None:
            runs.append(info)
    return runs


def _parameter_int(info: RunInfo, *keys: str) -> int | None:
    for key in keys:
        value = info.parameters.get(key)
        if value is None:
            continue
        try:
            return int(value)
        except ValueError:
            pass
    return None


def _infer_mcheb(info: RunInfo) -> int | None:
    value = _parameter_int(info, 'M_chebmoms', 'M_cheb', 'M_conductivity', 'M_dos')
    if value is not None:
        return value

    for path in sorted(info.path.glob('meanSpectralOp1aGrKPM_M*_state*JACKSON.dat')):
        match = DOS_FILE_RE.fullmatch(path.name)
        if match is not None:
            return int(match.group('mcheb'))
    return None


def _infer_mopt(info: RunInfo) -> int | None:
    return _parameter_int(info, 'M_optical', 'M_opt')


def select_runs(
    runs: list[RunInfo],
    folders: list[str] | None = None,
    models: list[str] | None = None,
    corrections: list[str] | None = None,
    structures: list[str] | None = None,
    ndups: list[int] | None = None,
    seeds: list[int] | None = None,
    mchebs: list[int] | None = None,
    mopts: list[int] | None = None,
    averaged: bool | None = None,
) -> list[RunInfo]:
    selected: list[RunInfo] = []

    for info in runs:
        if folders is not None and info.name not in folders:
            continue
        if models is not None and info.model not in models:
            continue
        if corrections is not None and info.correction not in corrections:
            continue
        if structures is not None and info.structure not in structures:
            continue
        if ndups is not None and info.ndup not in ndups:
            continue
        if seeds is not None and info.seed not in seeds:
            continue
        if averaged is True and not info.averaged:
            continue
        if averaged is False and info.averaged:
            continue
        if mchebs is not None and _infer_mcheb(info) not in mchebs:
            continue
        if mopts is not None and _infer_mopt(info) not in mopts:
            continue
        selected.append(info)

    return selected


def _find_dos_file(info: RunInfo) -> Path | None:
    candidates = sorted(info.path.glob('meanSpectralOp1aGrKPM_M*_state*JACKSON.dat'))
    if not candidates:
        return None

    target_m = _infer_mcheb(info)
    if target_m is not None:
        matching = [p for p in candidates if f'KPM_M{target_m}_' in p.name]
        if matching:
            return matching[0]
    return candidates[0]


def _find_kubo_file(info: RunInfo) -> Path | None:
    candidates = sorted(info.path.glob('KuboBastin_*JACKSON.dat'))
    return candidates[0] if candidates else None


def _load_optional_table(path: Path | None) -> np.ndarray | None:
    if path is None or not path.is_file():
        return None
    return np.loadtxt(path, dtype=complex)


def load_run(info: RunInfo) -> RunData:
    optical = info.path / 'Optical'
    required = {
        'energies': optical / 'energies.txt',
        'omegas': optical / 'omegas.txt',
        'conductivity': optical / 'Conductivity.txt',
        'epsilon': optical / 'Epsilon.txt',
    }

    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f'{info.name} is missing required optical files:\n  ' + '\n  '.join(missing)
        )

    dos_path = _find_dos_file(info)
    kubo_path = _find_kubo_file(info)

    return RunData(
        info=info,
        Egrid=np.loadtxt(required['energies']),
        OmegaGrid=np.loadtxt(required['omegas']),
        Cond=np.loadtxt(required['conductivity'], dtype=complex),
        Eps=np.loadtxt(required['epsilon'], dtype=complex),
        dos=_load_optional_table(dos_path),
        dos_path=dos_path,
        kubo=_load_optional_table(kubo_path),
        kubo_path=kubo_path,
    )


# -----------------------------------------------------------------------------
# Seed averaging
# -----------------------------------------------------------------------------


def _require_same_shape_and_grid(
    arrays: list[np.ndarray],
    description: str,
    grids: bool = False,
) -> None:
    reference = arrays[0]
    for index, array in enumerate(arrays[1:], start=2):
        if array.shape != reference.shape:
            raise ValueError(
                f'{description} shape mismatch between seed 1 and seed {index}: '
                f'{reference.shape} != {array.shape}'
            )
        if grids and not np.allclose(array, reference, rtol=1e-10, atol=1e-12):
            raise ValueError(f'{description} values differ between seeds.')


def _save_complex(path: Path, array: np.ndarray) -> None:
    np.savetxt(path, array, fmt='%.18e')


def _save_numeric(path: Path, array: np.ndarray) -> None:
    if np.iscomplexobj(array) and np.any(np.abs(np.imag(array)) > 0):
        _save_complex(path, array)
    else:
        np.savetxt(path, np.real(array), fmt='%.18e')


def _average_table_preserve_first_column(tables: list[np.ndarray], description: str) -> np.ndarray:
    normalised = [np.asarray(table) for table in tables]
    _require_same_shape_and_grid(normalised, description)

    if normalised[0].ndim == 2 and normalised[0].shape[1] >= 2:
        first_columns = [table[:, 0] for table in normalised]
        _require_same_shape_and_grid(first_columns, f'{description} first column', grids=True)
        result = np.mean(np.stack(normalised, axis=0), axis=0)
        result[:, 0] = normalised[0][:, 0]
        return result

    return np.mean(np.stack(normalised, axis=0), axis=0)


def _average_filename(filename: str) -> str:
    name = re.sub(r'statestate_\d+', 'state_seed_average', filename)
    name = re.sub(r'state_\d+', 'state_seed_average', name)
    return name


def _common_parameter_value(infos: list[RunInfo], key: str) -> str | None:
    values = {info.parameters.get(key) for info in infos if key in info.parameters}
    if len(values) == 1:
        return next(iter(values))
    return None


def average_seed_group(base_dir: Path, infos: list[RunInfo]) -> RunInfo:
    if not infos:
        raise ValueError('No seed folders were supplied for averaging.')
    if any(info.seed is None for info in infos):
        raise ValueError('Seed averaging accepts only folders containing _seedN.')

    group_keys = {(i.model, i.correction, i.structure, i.ndup) for i in infos}
    if len(group_keys) != 1:
        raise ValueError('Seed averaging requires the same model, correction, structure and ndup.')

    infos = sorted(infos, key=lambda item: item.seed if item.seed is not None else -1)
    datasets = [load_run(info) for info in infos]

    egrids = [data.Egrid for data in datasets]
    ogrids = [data.OmegaGrid for data in datasets]
    conds = [data.Cond for data in datasets]
    epsilons = [data.Eps for data in datasets]

    _require_same_shape_and_grid(egrids, 'Energy grid', grids=True)
    _require_same_shape_and_grid(ogrids, 'Photon-energy grid', grids=True)
    _require_same_shape_and_grid(conds, 'Conductivity')
    _require_same_shape_and_grid(epsilons, 'Epsilon')

    first = infos[0]
    output_name = first.group_name
    output_dir = base_dir / output_name
    optical_dir = output_dir / 'Optical'
    optical_dir.mkdir(parents=True, exist_ok=True)

    np.savetxt(optical_dir / 'energies.txt', egrids[0], fmt='%.18e')
    np.savetxt(optical_dir / 'omegas.txt', ogrids[0], fmt='%.18e')
    _save_complex(optical_dir / 'Conductivity.txt', np.mean(np.stack(conds, axis=0), axis=0))
    _save_complex(optical_dir / 'Epsilon.txt', np.mean(np.stack(epsilons, axis=0), axis=0))

    dos_datasets = [data for data in datasets if data.dos is not None and data.dos_path is not None]
    if len(dos_datasets) == len(datasets):
        dos_average = _average_table_preserve_first_column(
            [data.dos for data in dos_datasets if data.dos is not None],
            'DOS data',
        )
        dos_name = _average_filename(dos_datasets[0].dos_path.name)
        _save_numeric(output_dir / dos_name, dos_average)
    else:
        print(f'WARNING: DOS was not averaged for {output_name} because one or more seeds have no DOS file.')

    kubo_datasets = [data for data in datasets if data.kubo is not None and data.kubo_path is not None]
    if len(kubo_datasets) == len(datasets):
        kubo_average = _average_table_preserve_first_column(
            [data.kubo for data in kubo_datasets if data.kubo is not None],
            'Kubo-Bastin data',
        )
        kubo_name = _average_filename(kubo_datasets[0].kubo_path.name)
        _save_numeric(output_dir / kubo_name, kubo_average)
    else:
        print(
            f'WARNING: Kubo-Bastin data were not averaged for {output_name} '
            'because one or more seeds have no Kubo-Bastin file.'
        )

    seeds = [str(info.seed) for info in infos]
    parameter_lines = [
        f'model={first.model}',
        f'correction_tag={first.correction}',
        f'structure_name={first.structure}',
        f'n_dup_x={first.ndup}',
        f'n_dup_y={first.ndup}',
        'n_dup_z=1',
        f'seed_average={",".join(seeds)}',
        f'number_of_seeds={len(seeds)}',
        'source_folders=' + ','.join(info.name for info in infos),
    ]

    for key in (
        'Bounds',
        'ConductivityOperatorName',
        'M_chebmoms',
        'M_optical',
        'broadening_resum',
        'use_ring_correction',
        'use_length_correction',
    ):
        value = _common_parameter_value(infos, key)
        if value is not None:
            parameter_lines.append(f'{key}={value}')

    (output_dir / 'run_parameters.txt').write_text('\n'.join(parameter_lines) + '\n')

    averaged_info = _parse_run_folder(output_dir)
    if averaged_info is None:
        raise RuntimeError(f'Failed to parse the averaged folder name: {output_name}')

    print(f'Created seed average: {output_dir}')
    return averaged_info


def average_selected_seed_groups(base_dir: Path, infos: list[RunInfo]) -> list[RunInfo]:
    groups: dict[tuple[str, str, str, int], list[RunInfo]] = defaultdict(list)
    for info in infos:
        if info.seed is not None:
            groups[(info.model, info.correction, info.structure, info.ndup)].append(info)

    averaged: list[RunInfo] = []
    for key in sorted(groups):
        group = groups[key]
        if len(group) < 2:
            print(f'Skipped seed average for {group[0].group_name}: only one seed was selected.')
            continue
        averaged.append(average_seed_group(base_dir, group))
    return averaged


# -----------------------------------------------------------------------------
# Plot calculations
# -----------------------------------------------------------------------------


def _renorm_eps(epsilon: np.ndarray) -> np.ndarray:
    return 1 + (epsilon - 1) * H_SIM / H_EFF


def _nk(epsilon: np.ndarray) -> np.ndarray:
    eps1, eps2 = epsilon.real, epsilon.imag
    k2 = (-eps1 + np.sqrt(eps1**2 + eps2**2)) / 2
    n2 = (eps1 + np.sqrt(eps1**2 + eps2**2)) / 2
    return np.sqrt(n2) + 1j * np.sqrt(k2)


def _safe_index(grid: np.ndarray, value: float) -> int:
    index = int(np.searchsorted(grid, value))
    return min(max(index, 0), len(grid) - 1)


def _cond_mu(data: RunData, mu: float) -> np.ndarray:
    return data.Cond[:, _safe_index(data.Egrid, mu)]


def _eps_mu(data: RunData, mu: float) -> np.ndarray:
    return _renorm_eps(data.Eps[:, _safe_index(data.Egrid, mu)])


def _cond_w(data: RunData, omega: float) -> np.ndarray:
    return data.Cond[_safe_index(data.OmegaGrid, omega), :]


def _find_fermi(dos_table: np.ndarray | None) -> float | None:
    if dos_table is None:
        return None

    table = np.asarray(dos_table)
    if table.ndim != 2 or table.shape[1] < 2:
        return None

    energies = np.real(table[:, 0])
    dos = np.nan_to_num(np.real(table[:, 1]), nan=0.0)
    cross_val = ELECTRONS_PER_ATOM / 2
    cumulative = integrate.cumulative_trapezoid(dos, energies, initial=0)
    if cumulative[-1] == 0:
        return None
    cumulative = ORBITALS_PER_ATOM * cumulative / cumulative[-1]
    matches = np.argwhere(cumulative > cross_val)
    if len(matches) == 0:
        return None

    index = int(matches[0][0])
    if index == 0:
        return float(energies[0])

    x1, y1 = energies[index - 1], cumulative[index - 1]
    x2, y2 = energies[index], cumulative[index]
    return float((cross_val - y1) * (x2 - x1) / (y2 - y1) + x1)


def _field_value(info: RunInfo, field_name: str) -> str:
    if field_name == 'seed':
        return 'seed average' if info.seed is None else f'seed={info.seed}'
    if field_name == 'correction':
        return info.correction
    if field_name == 'structure':
        return info.structure
    if field_name == 'ndup':
        return f'ndup={info.ndup}'
    if field_name == 'model':
        return info.model
    return info.name


def _labels(datasets: list[RunData], compare_by: str | None = None) -> dict[str, str]:
    if compare_by is None:
        return {data.info.name: data.info.name for data in datasets}

    provisional = {data.info.name: _field_value(data.info, compare_by) for data in datasets}
    counts: dict[str, int] = defaultdict(int)
    for label in provisional.values():
        counts[label] += 1

    return {
        name: (label if counts[label] == 1 else name)
        for name, label in provisional.items()
    }


def _save(fig: plt.Figure, save_dir: Path, name: str, tag: str | None = None) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    filename = f'{name}_{tag}.png' if tag else f'{name}.png'
    fig.tight_layout()
    fig.savefig(save_dir / filename, bbox_inches='tight')


def plot_DOS(
    datasets: list[RunData],
    save_dir: Path,
    labels: dict[str, str],
    tag: str | None,
    show: bool,
) -> None:
    available = [data for data in datasets if data.dos is not None]
    if not available:
        print('Skipped DOS: no selected folder contains a DOS file.')
        return

    save_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=POSTER_FIGSIZE)
    fermi_levels: list[tuple[str, float]] = []

    for data in available:
        table = np.asarray(data.dos)
        energies = np.real(table[:, 0])
        dos = np.nan_to_num(np.real(table[:, 1]), nan=0.0)
        line, = ax.plot(
            energies,
            dos,
            label=labels[data.info.name],
            alpha=LINE_ALPHA,
            lw=LINE_WIDTH,
        )

        fermi = _find_fermi(table)
        if fermi is not None:
            ax.axvline(
                fermi,
                ls='dashed',
                color=line.get_color(),
                lw=0.8,
                alpha=0.7,
                label=f'{labels[data.info.name]}, Ef={fermi:.3f}',
            )
            print(f'  {data.info.name}: E_Fermi = {fermi:.4f} eV')
            fermi_levels.append((data.info.name, fermi))
        else:
            print(f'  {data.info.name}: E_Fermi not found.')

    if fermi_levels:
        filename = f'Efermi_{tag}.dat' if tag else 'Efermi.dat'
        with (save_dir / filename).open('w') as handle:
            for name, fermi in fermi_levels:
                handle.write(f'{name}\t{fermi:.6f}\n')

    ax.set_xlabel(r'Energy $E$ (eV)', fontsize=FONTSIZE_AXIS)
    ax.set_ylabel('DOS (a.u.)', fontsize=FONTSIZE_AXIS)
    ax.tick_params(direction='in', labelsize=FONTSIZE_TICK)
    ax.legend(fontsize=FONTSIZE_LEGEND)
    ax.set_xlim([-10, 10])
    ax.set_title('Density of States', fontsize=FONTSIZE_TITLE)
    _save(fig, save_dir, 'DOS', tag)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_DCCond(
    datasets: list[RunData],
    save_dir: Path,
    labels: dict[str, str],
    tag: str | None,
    show: bool,
) -> None:
    fig, ax = plt.subplots(figsize=POSTER_FIGSIZE)
    for data in datasets:
        row = 1 if data.Cond.shape[0] > 1 else 0
        ax.plot(
            data.Egrid,
            np.real(data.Cond[row, :]),
            label=labels[data.info.name],
            alpha=LINE_ALPHA,
            lw=LINE_WIDTH,
        )
    ax.set_xlabel(r'Energy $E$ (eV)', fontsize=FONTSIZE_AXIS)
    ax.set_ylabel(r'Re$[\sigma(E, \omega=0^+)]$', fontsize=FONTSIZE_AXIS)
    ax.tick_params(direction='in', labelsize=FONTSIZE_TICK)
    ax.legend(fontsize=FONTSIZE_LEGEND)
    ax.set_xlim([-10, 10])
    ax.set_title('DC Conductivity', fontsize=FONTSIZE_TITLE)
    _save(fig, save_dir, 'DCCond', tag)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_OptCondfixedOmega(
    datasets: list[RunData],
    save_dir: Path,
    labels: dict[str, str],
    omega: float,
    tag: str | None,
    show: bool,
) -> None:
    fig, ax = plt.subplots(figsize=POSTER_FIGSIZE)
    for data in datasets:
        ax.plot(
            data.Egrid,
            np.real(_cond_w(data, omega)),
            label=labels[data.info.name],
            alpha=LINE_ALPHA,
            lw=LINE_WIDTH,
        )
    ax.set_xlabel(r'Energy $E$ (eV)', fontsize=FONTSIZE_AXIS)
    ax.set_ylabel(
        rf'Re$[\sigma(E, \omega_0 \approx {omega:.1f}$ eV$)]$, $e^2/\hbar$',
        fontsize=FONTSIZE_AXIS,
    )
    ax.tick_params(direction='in', labelsize=FONTSIZE_TICK)
    ax.legend(fontsize=FONTSIZE_LEGEND)
    ax.set_xlim([-10, 10])
    ax.set_title(
        rf'Optical Conductivity at $\omega_0$ $\approx$ {omega:.1f}',
        fontsize=FONTSIZE_TITLE,
    )
    _save(fig, save_dir, 'OptCondfixedOmega', tag)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_OptCondfixedMu(
    datasets: list[RunData],
    save_dir: Path,
    labels: dict[str, str],
    mu: float,
    use_fermi: bool,
    tag: str | None,
    show: bool,
) -> None:
    fig, ax = plt.subplots(figsize=POSTER_FIGSIZE)

    for data in datasets:
        mu_value = mu
        if use_fermi:
            fermi = _find_fermi(data.dos)
            if fermi is not None:
                mu_value = fermi
                print(f'  {data.info.name}: using E_Fermi = {fermi:.4f} eV')
            else:
                print(f'  {data.info.name}: E_Fermi unavailable, using mu={mu}.')

        ax.plot(
            data.OmegaGrid,
            np.real(_cond_mu(data, mu_value)),
            label=labels[data.info.name],
            alpha=LINE_ALPHA,
            lw=LINE_WIDTH,
        )

    ax.set_xlabel(r'Photon energy $\hbar\omega$ (eV)', fontsize=FONTSIZE_AXIS)
    if use_fermi:
        ax.set_ylabel(r'Re$[\sigma(\mu = E_F, \omega)]$, $e^2/\hbar$', fontsize=FONTSIZE_AXIS)
        ax.set_title(r'Optical Conductivity at $\mu = E_F$', fontsize=FONTSIZE_TITLE)
    else:
        ax.set_ylabel(
            rf'Re$[\sigma(\mu \approx {mu:.1f}$ eV$, \omega)]$, $e^2/\hbar$',
            fontsize=FONTSIZE_AXIS,
        )
        ax.set_title(
            rf'Optical Conductivity at $\mu$ $\approx {mu:.1f}$ eV',
            fontsize=FONTSIZE_TITLE,
        )
    ax.tick_params(direction='in', labelsize=FONTSIZE_TICK)
    ax.legend(fontsize=FONTSIZE_LEGEND)
    ax.set_xlim([0, 10])
    ax.set_ylim([0, 0.8])
    _save(fig, save_dir, 'OptCondfixedMu', tag)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_OptCondMultiMu(
    datasets: list[RunData],
    save_dir: Path,
    labels: dict[str, str],
    mu_list: list[float],
    tag: str | None,
    show: bool,
) -> None:
    fig, ax = plt.subplots(figsize=POSTER_FIGSIZE)
    for data in datasets:
        for mu in mu_list:
            ax.plot(
                data.OmegaGrid,
                np.real(_cond_mu(data, mu)),
                label=rf'{labels[data.info.name]}, $\mu$={mu:.1f} eV',
                alpha=LINE_ALPHA,
                lw=LINE_WIDTH,
            )
    ax.set_xlabel(r'Photon energy $\hbar\omega$ (eV)', fontsize=FONTSIZE_AXIS)
    ax.set_ylabel(r'Re$[\sigma(\mu, \omega)]$', fontsize=FONTSIZE_AXIS)
    ax.set_xlim([0, 10])
    ax.set_ylim([0, 0.8])
    ax.set_title(r'Optical Conductivity at Different $\mu$ Values', fontsize=FONTSIZE_TITLE)
    ax.tick_params(direction='in', labelsize=FONTSIZE_TICK)
    ax.legend(fontsize=FONTSIZE_LEGEND)
    _save(fig, save_dir, 'OptCondMultiMu', tag)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_Epsilon(
    datasets: list[RunData],
    save_dir: Path,
    labels: dict[str, str],
    mu: float,
    tag: str | None,
    show: bool,
) -> None:
    fig, ax = plt.subplots(figsize=POSTER_FIGSIZE)
    for data in datasets:
        epsilon = _eps_mu(data, mu)
        ax.plot(
            data.OmegaGrid,
            np.real(epsilon),
            label=f'Re, {labels[data.info.name]}',
            alpha=LINE_ALPHA,
            lw=LINE_WIDTH,
        )
        ax.plot(
            data.OmegaGrid,
            np.imag(epsilon),
            ls='--',
            label=f'Im, {labels[data.info.name]}',
            alpha=LINE_ALPHA,
            lw=LINE_WIDTH,
        )
    ax.set_xlabel(r'Photon energy $\hbar\omega$ (eV)', fontsize=FONTSIZE_AXIS)
    ax.set_ylabel(r'$\epsilon(\omega)$', fontsize=FONTSIZE_AXIS)
    ax.set_xlim(0, None)
    ax.set_ylim([0, 10])
    ax.axhline(0, ls='dotted', color='black', lw=0.5)
    ax.axhline(1, ls='dotted', color='black', lw=0.5)
    ax.tick_params(direction='in', labelsize=FONTSIZE_TICK)
    ax.legend(fontsize=FONTSIZE_LEGEND, ncol=2)
    _save(fig, save_dir, 'Epsilon', tag)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_RefIndex(
    datasets: list[RunData],
    save_dir: Path,
    labels: dict[str, str],
    mu: float,
    wavelength: bool,
    tag: str | None,
    show: bool,
) -> None:
    fig, ax = plt.subplots(figsize=POSTER_FIGSIZE)
    for data in datasets:
        refractive = _nk(_eps_mu(data, mu))
        if wavelength:
            nonzero = data.OmegaGrid != 0
            x = VAL_HC / data.OmegaGrid[nonzero]
            values = refractive[nonzero]
            xlabel = r'Wavelength $\lambda$ (nm)'
        else:
            x = data.OmegaGrid
            values = refractive
            xlabel = r'Photon energy $\hbar\omega$ (eV)'

        ax.plot(
            x,
            np.real(values),
            label=f'n, {labels[data.info.name]}',
            alpha=LINE_ALPHA,
            lw=LINE_WIDTH,
        )
        ax.plot(
            x,
            np.imag(values),
            ls='--',
            label=f'k, {labels[data.info.name]}',
            alpha=LINE_ALPHA,
            lw=LINE_WIDTH,
        )

    ax.set_xlabel(xlabel, fontsize=FONTSIZE_AXIS)
    ax.set_ylabel(r'Complex refractive index $N$', fontsize=FONTSIZE_AXIS)
    if wavelength:
        ax.set_xlim(400, 2000)
    else:
        ax.set_xlim(0, None)
    ax.set_ylim([0, 10])
    ax.axhline(1, ls='dotted', color='black', lw=0.5)
    ax.tick_params(direction='in', labelsize=FONTSIZE_TICK)
    ax.legend(fontsize=FONTSIZE_LEGEND, ncol=2)
    mode = 'wavelength' if wavelength else 'energy'
    _save(fig, save_dir, f'RefIndex_{mode}', tag)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_OptCond2D(
    datasets: list[RunData],
    save_dir: Path,
    labels: dict[str, str],
    tag: str | None,
    show: bool,
) -> None:
    for data in datasets:
        fig, ax = plt.subplots(figsize=POSTER_FIGSIZE)
        pcm = ax.pcolormesh(
            data.Egrid,
            data.OmegaGrid,
            np.real(data.Cond),
            cmap='viridis',
            vmin=COND2D_VMIN,
            vmax=COND2D_VMAX,
        )
        ax.set_xlabel(r'Chemical potential $\mu$ (eV)', fontsize=FONTSIZE_AXIS)
        ax.set_ylabel(r'Photon energy $\hbar\omega$ (eV)', fontsize=FONTSIZE_AXIS)
        ax.tick_params(direction='in', labelsize=FONTSIZE_TICK)
        colourbar = fig.colorbar(pcm, ax=ax, extend='max')
        colourbar.set_label(
            r'Optical Conductivity Re$[\sigma(\mu, \omega)]$, $e^2/\hbar$',
            fontsize=FONTSIZE_AXIS,
        )
        colourbar.ax.tick_params(labelsize=FONTSIZE_TICK)
        ax.set_title(labels[data.info.name], fontsize=FONTSIZE_TITLE)
        plot_tag = data.info.name if len(datasets) > 1 else tag
        _save(fig, save_dir, 'OptCond2D', plot_tag)
        if show:
            plt.show()
        else:
            plt.close(fig)


def make_plots(
    datasets: list[RunData],
    save_dir: Path,
    plot_names: list[str],
    mu: float,
    omega: float,
    mu_list: list[float],
    use_fermi: bool,
    compare_by: str | None = None,
    tag: str | None = None,
    show: bool = False,
) -> None:
    if not datasets:
        raise ValueError('No data were supplied for plotting.')

    labels = _labels(datasets, compare_by)
    requested = list(PLOT_NAMES) if 'all' in plot_names else plot_names

    for name in requested:
        if name == 'DOS':
            plot_DOS(datasets, save_dir, labels, tag, show)
        elif name == 'DCCond':
            plot_DCCond(datasets, save_dir, labels, tag, show)
        elif name == 'OptCondfixedOmega':
            plot_OptCondfixedOmega(datasets, save_dir, labels, omega, tag, show)
        elif name == 'OptCondfixedMu':
            plot_OptCondfixedMu(datasets, save_dir, labels, mu, use_fermi, tag, show)
        elif name == 'OptCondMultiMu':
            plot_OptCondMultiMu(datasets, save_dir, labels, mu_list, tag, show)
        elif name == 'Epsilon':
            plot_Epsilon(datasets, save_dir, labels, mu, tag, show)
        elif name == 'RefIndex':
            plot_RefIndex(datasets, save_dir, labels, mu, False, tag, show)
        elif name == 'RefIndexWavelength':
            plot_RefIndex(datasets, save_dir, labels, mu, True, tag, show)
        elif name == 'OptCond2D':
            plot_OptCond2D(datasets, save_dir, labels, tag, show)
        else:
            raise ValueError(f'Unknown plot name: {name}')


# -----------------------------------------------------------------------------
# Command execution
# -----------------------------------------------------------------------------


def _sanitise(text: str) -> str:
    return re.sub(r'[^A-Za-z0-9._-]+', '_', text)


def _comparison_output_dir(base_dir: Path, infos: list[RunInfo], compare_by: str) -> Path:
    fields = ('model', 'correction', 'structure', 'ndup', 'seed')
    parts = ['compare', compare_by]

    for field_name in fields:
        if field_name == compare_by:
            continue
        values = {getattr(info, field_name) for info in infos}
        if len(values) != 1:
            continue
        value = next(iter(values))
        if value is None:
            continue
        if field_name == 'ndup':
            parts.append(f'ndup{value}')
        elif field_name == 'seed':
            parts.append(f'seed{value}')
        else:
            parts.append(str(value))

    return base_dir / 'comparison_plots' / _sanitise('_'.join(parts))


def _load_selected(infos: list[RunInfo]) -> list[RunData]:
    datasets: list[RunData] = []
    for info in infos:
        try:
            datasets.append(load_run(info))
        except Exception as error:
            print(f'Skipped {info.name}: {error}', file=sys.stderr)
    return datasets


def _analyse_separately(infos: list[RunInfo], args: argparse.Namespace) -> None:
    for info in infos:
        print(f'Analysing: {info.name}')
        data = load_run(info)
        make_plots(
            [data],
            info.path / 'Optical',
            args.plots,
            args.mu,
            args.omega,
            args.mu_list,
            not args.no_fermi,
            tag=None,
            show=args.show,
        )


def _selection_kwargs(args: argparse.Namespace) -> dict:
    return dict(
        folders=getattr(args, 'folders', None),
        models=getattr(args, 'models', None),
        corrections=getattr(args, 'corrections', None),
        structures=getattr(args, 'structures', None),
        ndups=getattr(args, 'ndups', None),
        seeds=getattr(args, 'seeds', None),
        mchebs=getattr(args, 'mchebs', None),
        mopts=getattr(args, 'mopts', None),
    )


def _add_filters(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--folder', dest='folders', nargs='+', default=None)
    parser.add_argument('--model', dest='models', nargs='+', default=None)
    parser.add_argument('--correction', dest='corrections', nargs='+', choices=CORRECTIONS, default=None)
    parser.add_argument('--structure', dest='structures', nargs='+', default=None)
    parser.add_argument('--ndup', dest='ndups', nargs='+', type=int, default=None)
    parser.add_argument('--seed', dest='seeds', nargs='+', type=int, default=None)
    parser.add_argument('--mcheb', dest='mchebs', nargs='+', type=int, default=None)
    parser.add_argument('--mopt', dest='mopts', nargs='+', type=int, default=None)


def _add_plot_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        '--plots',
        nargs='+',
        default=['all'],
        choices=('all',) + PLOT_NAMES,
        help='Plots to create. Default: all.',
    )
    parser.add_argument('--mu', type=float, default=0.0)
    parser.add_argument('--omega', type=float, default=2.1)
    parser.add_argument('--mu-list', type=float, nargs='+', default=[-0.5, 0.0, 0.5])
    parser.add_argument('--no-fermi', action='store_true')
    parser.add_argument('--show', action='store_true')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Analyse LSQUANT folders named '
            'MODEL_CORRECTION_STRUCTURE_ndupN_seedS, compare selected runs and average seeds.'
        )
    )
    parser.add_argument('--base-dir', default=BASE_DIR)

    subparsers = parser.add_subparsers(dest='command', required=True)

    one = subparsers.add_parser('one', help='Analyse one named run folder.')
    one.add_argument('folder_name')
    _add_plot_options(one)

    all_command = subparsers.add_parser(
        'all',
        help='Analyse all selected seed folders separately, average their seeds and analyse the averages.',
    )
    _add_filters(all_command)
    _add_plot_options(all_command)

    compare = subparsers.add_parser('compare', help='Overlay selected runs in comparison plots.')
    _add_filters(compare)
    _add_plot_options(compare)
    compare.add_argument(
        '--compare-by',
        required=True,
        choices=('seed', 'correction', 'structure', 'ndup', 'model'),
    )
    compare.add_argument(
        '--averaged',
        action='store_true',
        help='Compare seed-averaged folders instead of raw _seedN folders.',
    )

    average = subparsers.add_parser('average', help='Average selected _seedN folders by run group.')
    _add_filters(average)
    _add_plot_options(average)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    base_dir = Path(args.base_dir).expanduser().resolve()
    runs = discover_runs(base_dir)

    if args.command == 'one':
        matching = [info for info in runs if info.name == args.folder_name]
        if not matching:
            parser.error(f'Run folder not found or name not recognised: {args.folder_name}')
        _analyse_separately(matching, args)
        return

    if args.command == 'compare':
        selected = select_runs(
            runs,
            averaged=True if args.averaged else False,
            **_selection_kwargs(args),
        )
        if len(selected) < 2:
            parser.error('Comparison requires at least two matching folders.')

        output_dir = _comparison_output_dir(base_dir, selected, args.compare_by)
        datasets = _load_selected(selected)
        if len(datasets) < 2:
            parser.error('Fewer than two selected folders contain readable optical data.')

        print('Comparison folders:')
        for info in selected:
            print(f'  {info.name}')
        print(f'Comparison output: {output_dir}')

        make_plots(
            datasets,
            output_dir,
            args.plots,
            args.mu,
            args.omega,
            args.mu_list,
            not args.no_fermi,
            compare_by=args.compare_by,
            tag=None,
            show=args.show,
        )
        return

    selected_raw = select_runs(
        runs,
        averaged=False,
        **_selection_kwargs(args),
    )
    if not selected_raw:
        parser.error('No raw _seedN folders match the selection.')

    if args.command == 'average':
        averaged = average_selected_seed_groups(base_dir, selected_raw)
        if not averaged:
            parser.error('No seed average was created. Each group needs at least two selected seeds.')
        _analyse_separately(averaged, args)
        return

    if args.command == 'all':
        _analyse_separately(selected_raw, args)
        averaged = average_selected_seed_groups(base_dir, selected_raw)
        if averaged:
            _analyse_separately(averaged, args)
        return

    parser.error(f'Unsupported command: {args.command}')


if __name__ == '__main__':
    main()

