"""
A retinotopy run recorded in the same session as a task run, taken through the whole
pipeline from files on disk: its own virmen .mat, TSeries folder and sync file, with
suite2p traces that cover both runs.

The ABF writer used for the fixtures stores one channel per file, so the virmen-iteration
channel and the galvo channel live in separate sync folders here. In a real session they
are two channels of the same file.
"""
import numpy as np
import pytest
from scipy.io import savemat

import synthetic_session as syn
from process_neural_data import alignment

TASK_FRAMES, RETINOTOPY_FRAMES = 30, 1250
N_ITERATIONS = 21000     # iteration k sits at sync sample 50 + 20*(k-1)


def retinotopy_run_matrix():
    """500 columns of ITI, then sweeps of 2000 columns each followed by 500 columns of ITI."""
    cols = np.arange(N_ITERATIONS, dtype=float)
    data = np.vstack([r * 10000 + cols for r in range(13)])
    data[7], data[8], data[11], data[12] = 1, 0, 0, 1
    for n, start in enumerate(range(500, N_ITERATIONS, 2500), start=1):
        data[8, start:] = 90 * ((n - 1) % 4)
        data[11, start:] = n
        data[12, start:start + 2000] = 0
    return data


@pytest.fixture
def session(tmp_path):
    imaging, galvo_sync, virmen_sync = tmp_path / 'imaging', tmp_path / 'galvo', tmp_path / 'virmen_its'
    galvo_sync.mkdir(), virmen_sync.mkdir()

    syn.make_tseries(imaging, 'TSeries-001', TASK_FRAMES)             # task run
    syn.make_tseries(imaging, 'TSeries-002', RETINOTOPY_FRAMES)       # retinotopy run
    syn.write_galvo_abf(galvo_sync / 'a.abf', TASK_FRAMES + 5)
    syn.write_galvo_abf(galvo_sync / 'b.abf', RETINOTOPY_FRAMES + 5)
    syn.write_iteration_abf(virmen_sync / 'a.abf', 20500)
    syn.write_iteration_abf(virmen_sync / 'b.abf', N_ITERATIONS)
    savemat(tmp_path / 'retino.mat', {'data': retinotopy_run_matrix()})

    # suite2p traces for the whole session: dff[n, f] = 1000*n + f
    n_frames = TASK_FRAMES + RETINOTOPY_FRAMES
    dff = 1000.0 * np.arange(3)[:, None] + np.arange(n_frames)[None, :]
    return tmp_path, str(imaging), str(galvo_sync), str(virmen_sync), dff


def test_retinotopy_run_is_aligned_on_its_own_from_a_mixed_session(session):
    tmp_path, imaging_path, galvo_sync, virmen_sync, dff = session
    align = alignment()

    start, stop = align.tseries_frame_range(imaging_path, ['TSeries-002'])
    dataCell, data = align.load_virmen_data({'virmen_base': str(tmp_path / 'retino')}, task='retinotopy')
    virmen_acq = align.align_virmen_iterations_to_digidata(virmen_sync, 0, sync_files=['b.abf'])
    alignment_info = align.get_frame_times_parallel(imaging_path, galvo_sync, 0, 0,
                                                    tseries_folders=['TSeries-002'], sync_files=['b.abf'])
    imaging = align.align_virmen_data(dff[:, start:stop], dff[:, start:stop], virmen_acq,
                                      alignment_info, data, dataCell, 'retinotopy')

    assert (start, stop) == (30, 1280)
    # sweeps start at columns 500, 3000, ..., 18000; the ninth (column 20500) never finishes
    assert list(imaging) == [f'trial_{n}' for n in range(1, 9)]
    assert all(trial['good_trial'] == 1 for trial in imaging.values())
    assert [t['virmen_trial_info']['sweep_direction'] for t in imaging.values()] == [0, 90, 180, 270] * 2

    # Sweep 1 starts at iteration 501 = sync sample 10050. Frame f of the run peaks at
    # sample 432 + 333*f, so the first frame after it is f = 29, which is frame 59 of the session.
    trial = imaging['trial_1']
    assert trial['dff'][0, 0] == 59
    assert trial['movement_in_imaging_time']['bar_pos'][0] == 90500
    assert trial['movement_in_imaging_time']['sweep_count'][0] == 1
