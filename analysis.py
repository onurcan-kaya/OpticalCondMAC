import os
import re
import glob

import numpy as np
from scipy import integrate

import matplotlib
if not os.environ.get('DISPLAY'):
	matplotlib.use('Agg')
import matplotlib.pyplot as plt


# PATHS AND SELECTION
PARENT_DIR = '/home/okaya/aGr_auto_example3'
MODEL_TAG = '2nd_nn_rings_length'
NDUP_TAG = 'ndup14'
SEEDS = list(range(0, 4))

SEED_SUBDIR = 'analysis'
COMPARISON_DIRNAME = 'comparison_plots'

DOS_PATTERN = 'meanSpectralOp1aGrKPM_M*_statestate_*JACKSON.dat'

# POSTPROCESSING CONSTANTS
H_SIM = 18.1536
H_EFF = 6.15
VAL_HC = 1239.8
ORBITALS_PER_ATOM = 1
ELECTRONS_PER_ATOM = 1

# PLOT TARGETS
OMEGA_FIXED = 2.7
DOS_XLIM = (-7.5, 7.5)
DC_XLIM = (-7.5, 7.5)
DC_ZOOM_XLIM = (-2.0, 2.0)
DC_ZOOM_YLIM = (0.0, 2.0)
LAMBDA_XLIM = (400.0, 2000.0)
LAMBDA_YLIM = (0.0, 10.0)

FONTSIZE_AXIS = 12
FONTSIZE_TICK = 10
FONTSIZE_LEGEND = 8
FONTSIZE_TITLE = 10

GRID_OF = {
	'DOS': 'DOSEnergies',
	'DCCond': 'Egrid',
	'CondFixedOmega': 'Egrid',
	'CondFixedMu': 'OmegaGrid',
	'EpsRe': 'OmegaGrid',
	'EpsIm': 'OmegaGrid',
	'RefN': 'OmegaGrid',
	'RefK': 'OmegaGrid',
}

PANELS = [
	dict(name='DOS', grid='DOSEnergies', curves=[('DOS', '', '-')],
		xlabel=r'Energy $E$ (eV)', ylabel='DOS (a.u.)',
		title='Density of States', xlim=DOS_XLIM, ylim=None,
		wavelength=False, vline=True),
	dict(name='DCCond', grid='Egrid', curves=[('DCCond', '', '-')],
		xlabel=r'Energy $E$ (eV)', ylabel=r'Re$[\sigma(E, \omega=0^{+})]$',
		title='DC Conductivity', xlim=DC_XLIM, ylim=None,
		wavelength=False, vline=False),
	dict(name='DCCond_zoom', grid='Egrid', curves=[('DCCond', '', '-')],
		xlabel=r'Energy $E$ (eV)', ylabel=r'Re$[\sigma(E, \omega=0^{+})]$',
		title='DC Conductivity', xlim=DC_ZOOM_XLIM, ylim=DC_ZOOM_YLIM,
		wavelength=False, vline=False),
	dict(name='CondFixedOmega', grid='Egrid', curves=[('CondFixedOmega', '', '-')],
		xlabel=r'Energy $E$ (eV)', ylabel=r'Re$[\sigma(E, \omega_{0})]$',
		title=r'Optical Conductivity at $\hbar\omega_{0}$ = %.2f eV' % OMEGA_FIXED,
		xlim=None, ylim=None, wavelength=False, vline=False),
	dict(name='CondFixedMu', grid='OmegaGrid', curves=[('CondFixedMu', '', '-')],
		xlabel=r'Photon energy $\hbar\omega$ (eV)',
		ylabel=r'Re$[\sigma(\mu=E_{F}, \omega)]$',
		title=r'Optical Conductivity at $E_{F}$', xlim=(0, None), ylim=None,
		wavelength=False, vline=False),
	dict(name='Epsilon', grid='OmegaGrid',
		curves=[('EpsRe', 'Re', '-'), ('EpsIm', 'Im', '--')],
		xlabel=r'Photon energy $\hbar\omega$ (eV)', ylabel=r'$\epsilon(\omega)$',
		title=r'Dielectric Function at $E_{F}$', xlim=(0, None), ylim=None,
		wavelength=False, vline=False),
	dict(name='RefIndex_energy', grid='OmegaGrid',
		curves=[('RefN', 'n', '-'), ('RefK', 'k', '--')],
		xlabel=r'Photon energy $\hbar\omega$ (eV)',
		ylabel=r'Complex refractive index $N$',
		title=r'Refractive Index at $E_{F}$', xlim=(0, None), ylim=None,
		wavelength=False, vline=False),
	dict(name='RefIndex_wavelength', grid='OmegaGrid',
		curves=[('RefN', 'n', '-'), ('RefK', 'k', '--')],
		xlabel=r'Wavelength $\lambda$ (nm)',
		ylabel=r'Complex refractive index $N$',
		title=r'Refractive Index at $E_{F}$', xlim=LAMBDA_XLIM, ylim=LAMBDA_YLIM,
		wavelength=True, vline=False),
]

DATA_COLUMNS = [
	('DOS', 'DOSEnergies', ['DOS'], 'Energy (eV) | DOS (a.u.)'),
	('DCCond', 'Egrid', ['DCCond'], 'Energy (eV) | Re[sigma(E, omega->0)]'),
	('CondFixedOmega', 'Egrid', ['CondFixedOmega'],
		'Energy (eV) | Re[sigma(E, omega_0 = %.2f eV)]' % OMEGA_FIXED),
	('CondFixedMu', 'OmegaGrid', ['CondFixedMu'],
		'Photon energy (eV) | Re[sigma(mu = E_F, omega)]'),
	('Epsilon', 'OmegaGrid', ['EpsRe', 'EpsIm'],
		'Photon energy (eV) | Re[eps] | Im[eps]'),
	('RefIndex', 'OmegaGrid', ['RefN', 'RefK'],
		'Photon energy (eV) | n | k'),
]


def ensure_dir(path):
	if not os.path.isdir(path):
		os.makedirs(path)
	return path


def group_label(group):
	name = group
	if name.startswith(MODEL_TAG + '_'):
		name = name[len(MODEL_TAG) + 1:]
	if name.endswith('_' + NDUP_TAG):
		name = name[:-(len(NDUP_TAG) + 1)]
	p = name.split('-')
	if len(p) >= 5:
		return '%s, q3=%s.%s' % (p[1], p[3], p[4])
	return name


def find_groups():
	groups = {}
	for entry in sorted(os.listdir(PARENT_DIR)):
		if not os.path.isdir(os.path.join(PARENT_DIR, entry)):
			continue
		m = re.match(r'^(.+)_seed(\d+)$', entry)
		if m is None:
			continue
		group = m.group(1)
		seed = int(m.group(2))
		if not group.startswith(MODEL_TAG + '_'):
			continue
		if not group.endswith('_' + NDUP_TAG):
			continue
		if seed not in SEEDS:
			continue
		groups.setdefault(group, []).append(seed)
	for group in groups:
		groups[group] = sorted(groups[group])
	return groups


def renorm_eps(eps):
	return 1 + (eps - 1) * H_SIM / H_EFF


def nk(eps):
	e1, e2 = eps.real, eps.imag
	k2 = (-e1 + np.sqrt(e1**2 + e2**2)) / 2
	n2 = (e1 + np.sqrt(e1**2 + e2**2)) / 2
	return np.sqrt(n2) + 1j * np.sqrt(k2)


def fermi_level(energies, dos):
	den = np.nan_to_num(dos, nan=0.0)
	cross = ELECTRONS_PER_ATOM / 2
	cum = integrate.cumulative_trapezoid(den, energies, initial=0)
	if cum[-1] == 0:
		return None
	cum = ORBITALS_PER_ATOM * cum / cum[-1]
	m = np.argwhere(cum > cross)
	if len(m) == 0:
		return None
	i = m[0][0]
	if i == 0:
		return energies[0]
	x1, y1 = energies[i - 1], cum[i - 1]
	x2, y2 = energies[i], cum[i]
	return (cross - y1) * (x2 - x1) / (y2 - y1) + x1


def align(x_ref, x, y):
	if x.shape == x_ref.shape and np.allclose(x, x_ref):
		return y
	return np.interp(x_ref, x, y)


def clamp_index(idx, size):
	return int(min(max(idx, 0), size - 1))


def load_seed(path):
	optical = os.path.join(path, 'Optical')
	data = {}
	try:
		data['Egrid'] = np.loadtxt(os.path.join(optical, 'energies.txt'))
		data['OmegaGrid'] = np.loadtxt(os.path.join(optical, 'omegas.txt'))
		data['Cond'] = np.loadtxt(os.path.join(optical, 'Conductivity.txt'), dtype=complex)
		data['Eps'] = np.loadtxt(os.path.join(optical, 'Epsilon.txt'), dtype=complex)
	except Exception as exc:
		print('    optical not loaded (%s)' % exc)
		return None
	hit = sorted(glob.glob(os.path.join(path, DOS_PATTERN)))
	if not hit:
		print('    DOS file not found')
		data['DOSEnergies'] = None
		data['DOS'] = None
		return data
	dos = np.loadtxt(hit[0])
	data['DOSEnergies'] = dos[:, 0]
	data['DOS'] = np.nan_to_num(dos[:, 1], nan=0.0)
	return data


def seed_entry(data, label):
	grids = {'Egrid': data['Egrid'], 'OmegaGrid': data['OmegaGrid']}
	values = {}
	ef = None
	if data['DOS'] is not None:
		grids['DOSEnergies'] = data['DOSEnergies']
		values['DOS'] = data['DOS']
		ef = fermi_level(data['DOSEnergies'], data['DOS'])
	values['DCCond'] = np.real(data['Cond'][1, :])
	iw = clamp_index(np.searchsorted(data['OmegaGrid'], OMEGA_FIXED), data['OmegaGrid'].size)
	values['CondFixedOmega'] = np.real(data['Cond'][iw, :])
	if ef is not None:
		imu = clamp_index(np.searchsorted(data['Egrid'], ef), data['Egrid'].size)
		values['CondFixedMu'] = np.real(data['Cond'][:, imu])
		eps = renorm_eps(data['Eps'][:, imu])
		values['EpsRe'] = np.real(eps)
		values['EpsIm'] = np.imag(eps)
		refr = nk(eps)
		values['RefN'] = np.real(refr)
		values['RefK'] = np.imag(refr)
	return dict(label=label, grids=grids, values=values, std={}, efermi=ef)


def plot_panel(panel, entries, folder, show_band):
	fig, ax = plt.subplots(dpi=150)
	plotted = False
	for entry in entries:
		x = entry['grids'].get(panel['grid'])
		if x is None:
			continue
		if panel['wavelength']:
			mask = x > 0
			x_plot = VAL_HC / x[mask]
		else:
			mask = np.ones(x.shape, dtype=bool)
			x_plot = x
		colour = None
		for key, curve_label, style in panel['curves']:
			y = entry['values'].get(key)
			if y is None:
				continue
			if curve_label:
				label = '%s, %s' % (curve_label, entry['label'])
			else:
				label = entry['label']
			line, = ax.plot(x_plot, y[mask], style, label=label, lw=1.2)
			if colour is None:
				colour = line.get_color()
			if show_band:
				s = entry['std'].get(key)
				if s is not None:
					ax.fill_between(x_plot, (y - s)[mask], (y + s)[mask],
						color=line.get_color(), alpha=0.25, linewidth=0)
			plotted = True
		if panel['vline'] and entry['efermi'] is not None:
			ax.axvline(entry['efermi'], ls='dashed', lw=0.8, alpha=0.7,
				color=colour if colour else '0.4',
				label='Ef=%.3f eV' % entry['efermi'])
	if not plotted:
		plt.close(fig)
		return
	ax.set_xlabel(panel['xlabel'], fontsize=FONTSIZE_AXIS)
	ax.set_ylabel(panel['ylabel'], fontsize=FONTSIZE_AXIS)
	ax.set_title(panel['title'], fontsize=FONTSIZE_TITLE)
	if panel['xlim'] is not None:
		ax.set_xlim(panel['xlim'][0], panel['xlim'][1])
	if panel['ylim'] is not None:
		ax.set_ylim(panel['ylim'][0], panel['ylim'][1])
	ax.tick_params(direction='in', labelsize=FONTSIZE_TICK)
	ncol = 2 if len(entries) > 4 else 1
	ax.legend(fontsize=FONTSIZE_LEGEND, ncol=ncol)
	fig.savefig(os.path.join(folder, panel['name'] + '.png'), bbox_inches='tight')
	plt.close(fig)


def plot_map(data, folder, title):
	fig, ax = plt.subplots(dpi=150)
	pcm = ax.pcolormesh(data['Egrid'], data['OmegaGrid'], np.real(data['Cond']),
		cmap='Greys', shading='auto')
	ax.set_xlabel(r'Chemical potential $\mu$ (eV)', fontsize=FONTSIZE_AXIS)
	ax.set_ylabel(r'Photon energy $\hbar\omega$ (eV)', fontsize=FONTSIZE_AXIS)
	ax.tick_params(direction='in', labelsize=FONTSIZE_TICK)
	ax.set_title(title, fontsize=FONTSIZE_TITLE)
	fig.colorbar(pcm, ax=ax, label=r'Re$[\sigma(\mu, \omega)]$')
	fig.savefig(os.path.join(folder, 'OptCond2D.png'), bbox_inches='tight')
	plt.close(fig)


def save_curves(folder, grids, values, stds):
	for name, gname, keys, header in DATA_COLUMNS:
		x = grids.get(gname)
		if x is None:
			continue
		cols = [x]
		head = header
		complete = True
		for key in keys:
			y = values.get(key)
			if y is None:
				complete = False
				break
			cols.append(y)
			if stds is not None:
				s = stds.get(key)
				if s is None:
					complete = False
					break
				cols.append(s)
		if not complete:
			continue
		if stds is not None:
			head = head + ' (each data column followed by its standard deviation)'
		np.savetxt(os.path.join(folder, name + '.dat'), np.column_stack(cols), header=head)


def group_statistics(entries, label):
	grids = {}
	for gname in ('DOSEnergies', 'Egrid', 'OmegaGrid'):
		for entry in entries:
			if entry['grids'].get(gname) is not None:
				grids[gname] = entry['grids'][gname]
				break
	values = {}
	stds = {}
	for key in GRID_OF:
		gname = GRID_OF[key]
		x_ref = grids.get(gname)
		if x_ref is None:
			continue
		stack = []
		for entry in entries:
			y = entry['values'].get(key)
			x = entry['grids'].get(gname)
			if y is None or x is None:
				continue
			stack.append(align(x_ref, x, y))
		if not stack:
			continue
		arr = np.vstack(stack)
		values[key] = np.mean(arr, axis=0)
		stds[key] = np.std(arr, axis=0)
	efs = [e['efermi'] for e in entries if e['efermi'] is not None]
	ef_mean = float(np.mean(efs)) if efs else None
	ef_std = float(np.std(efs)) if efs else None
	return dict(label=label, grids=grids, values=values, std=stds,
		efermi=ef_mean, efermi_std=ef_std, n_seeds=len(entries))


def process_group(group, seeds):
	label = group_label(group)
	print('%s  [%s]' % (group, label))
	entries = []
	used = []
	for seed in SEEDS:
		if seed not in seeds:
			continue
		path = os.path.join(PARENT_DIR, '%s_seed%d' % (group, seed))
		print('  seed %d' % seed)
		data = load_seed(path)
		if data is None:
			continue
		entry = seed_entry(data, 'seed %d' % seed)
		seed_dir = ensure_dir(os.path.join(path, SEED_SUBDIR) if SEED_SUBDIR else path)
		save_curves(seed_dir, entry['grids'], entry['values'], None)
		for panel in PANELS:
			plot_panel(panel, [entry], seed_dir, False)
		plot_map(data, seed_dir, '%s, seed %d' % (label, seed))
		if entry['efermi'] is not None:
			with open(os.path.join(seed_dir, 'Efermi.dat'), 'w') as handle:
				handle.write('%.6f\n' % entry['efermi'])
			print('    E_Fermi = %.4f eV' % entry['efermi'])
		else:
			print('    E_Fermi not found')
		entries.append(entry)
		used.append(seed)
		del data
	if not entries:
		print('  no usable seeds')
		return None, used
	stats = group_statistics(entries, label)
	group_dir = ensure_dir(os.path.join(PARENT_DIR, group))
	save_curves(group_dir, stats['grids'], stats['values'], stats['std'])
	for panel in PANELS:
		plot_panel(panel, [stats], group_dir, True)
	with open(os.path.join(group_dir, 'Efermi.dat'), 'w') as handle:
		handle.write('# seeds averaged: %s\n' % ' '.join(str(s) for s in used))
		for entry, seed in zip(entries, used):
			if entry['efermi'] is not None:
				handle.write('seed%d\t%.6f\n' % (seed, entry['efermi']))
		if stats['efermi'] is not None:
			handle.write('mean\t%.6f\nstd\t%.6f\n' % (stats['efermi'], stats['efermi_std']))
	print('  averaged over %d seeds' % len(entries))
	return stats, used


def main():
	groups = find_groups()
	if not groups:
		print('No run folders matched %s ... %s under %s' % (MODEL_TAG, NDUP_TAG, PARENT_DIR))
		return
	summary = []
	means = []
	for group in sorted(groups):
		stats, used = process_group(group, groups[group])
		missing = [s for s in SEEDS if s not in used]
		summary.append((group, used, missing))
		if stats is not None:
			means.append(stats)
	if means:
		comparison_dir = ensure_dir(os.path.join(PARENT_DIR, COMPARISON_DIRNAME))
		for panel in PANELS:
			plot_panel(panel, means, comparison_dir, False)
		print('\nComparison written to %s' % comparison_dir)
	print('\nSeeds used')
	for group, used, missing in summary:
		print('  %s' % group)
		print('    used:    %s' % (' '.join(str(s) for s in used) if used else 'none'))
		print('    missing: %s' % (' '.join(str(s) for s in missing) if missing else 'none'))


if __name__ == '__main__':
	main()
