"""
Small hand-checkable sessions for the alignment tests.

Timing (one sync file):
  - 2000 virmen iterations. Iteration k (1-based, as recorded on the sync channel)
    is column k-1 of the virmen data matrix and sits at sync sample 100*k.
  - 1011 imaging frames. Frame f sits at sync sample 50 + 200*f, so iterations
    (1, 2) fall in frame 1, (3, 4) in frame 2, ... iteration k in frame ceil(k/2).

Values:
  - Row 0 of the data matrix is time and equals the column index.
  - Every other row r holds r*10000 + column, unless a session overrides it, so any
    value read back identifies the row and column it came from.
  - dff[n, f] = 1000*n + f.
"""
import numpy as np
from pyabf.abfWriter import writeABF1

N_ITERATIONS = 2000
N_FRAMES = 1011
N_NEURONS = 3


def data_matrix(n_rows):
    cols = np.arange(N_ITERATIONS, dtype=float)
    data = np.vstack([r * 10000 + cols for r in range(n_rows)])
    data[0] = cols
    return data


def sync_alignment():
    """virmen iterations and frame times for one sync file."""
    ids = np.arange(1, N_ITERATIONS + 1, dtype=float)
    virmen_aq = [{
        'actual_it_values': ids,
        'it_times': (ids * 100).astype(int),
        'positive_peaks': np.array([], dtype=int),
        'positive_peaks_values': np.array([]),
        'directory': 'sync_0000.abf',
    }]
    alignment_info = [{
        'imaging_id': 'TSeries-001',
        'sync_id': 'sync_0000.abf',
        'sync_sampling_rate': 10000,
        'frame_times': 50 + 200 * np.arange(N_FRAMES),
    }]
    return virmen_aq, alignment_info


def activity():
    dff = 1000.0 * np.arange(N_NEURONS)[:, None] + np.arange(N_FRAMES)[None, :]
    return dff, dff * 2


def tmaze_datacell():
    """Four trials: trial k starts at column 100 + 300*(k-1), runs 200 columns, then a 100 column ITI."""
    cell = {}
    for k in range(1, 5):
        start = 100 + 300 * (k - 1)
        cell[f'trial_{k}'] = {
            'start': float(start),
            'stop': float(start + 199),
            'correct': k % 2,
            'leftTurn': (k + 1) % 2,
            'condition': k,
            'itiCorrect': 2,
            'itiMiss': 4,
        }
    return cell


# Retinotopy layout: rows 7-12 are world, sweep direction, bar position, flicker phase,
# sweep count, in ITI.
RETINOTOPY_SWEEP_STARTS = [100, 500, 900, 1300, 1700]   # columns; each sweep lasts 300 columns
RETINOTOPY_DIRECTIONS = [0, 90, 180, 270, 0]


def retinotopy_matrix():
    """
    100 columns of ITI, then five sweeps of 300 columns each followed by 100 columns of ITI.
    The fifth sweep runs to the last column (the session was stopped mid-sweep).
    """
    data = data_matrix(13)
    data[7] = 3                      # current world
    data[8] = 0                      # sweep direction
    data[11] = 0                     # sweep count
    data[12] = 1                     # in ITI
    for n, (start, direction) in enumerate(zip(RETINOTOPY_SWEEP_STARTS, RETINOTOPY_DIRECTIONS), start=1):
        data[8, start:] = direction
        data[11, start:] = n
        data[12, start:start + 300] = 0
    return data


# ---------------------------------------------------------------- files on disk

SAMPLES_PER_FRAME = 333


def make_tseries(folder, name, n_frames):
    tseries = folder / name
    tseries.mkdir(parents=True)
    (tseries / f'{name}.xml').write_text('\n'.join('<Frame index="%d">' % i for i in range(n_frames)))


def write_galvo_abf(path, n_frames):
    """One sweep, one channel: a y-galvo sawtooth with n_frames peaks."""
    ramp = np.arange(n_frames * SAMPLES_PER_FRAME) % SAMPLES_PER_FRAME / SAMPLES_PER_FRAME
    signal = np.r_[np.zeros(100), ramp, np.zeros(100)]
    writeABF1(signal[None, :], str(path), 10000, units='V')


def write_iteration_abf(path, n_iterations):
    """One sweep, one channel: a -1 V pulse per virmen iteration, +0.1 V * k at iteration 10000 * k."""
    signal = np.zeros(n_iterations * 20 + 100)
    pulses = 50 + 20 * np.arange(n_iterations)
    signal[pulses] = -1
    for k in range(1, n_iterations // 10000 + 1):
        signal[pulses[10000 * k - 1]] = 0.1 * k
    writeABF1(signal[None, :], str(path), 10000, units='V')
