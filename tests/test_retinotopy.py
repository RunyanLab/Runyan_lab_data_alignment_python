"""Retinotopy sessions: 13-row virmen matrix, one trial per bar sweep, no dataCell."""
import numpy as np
import pytest
from scipy.io import savemat

import synthetic_session as syn
from process_neural_data import alignment


def bounds(trial):
    return trial['start_it'], trial['end_it'], trial['iti_start_it'], trial['iti_end_it']


# ---------------------------------------------------------------- cutting sweeps

def test_each_sweep_and_the_iti_after_it_is_one_trial():
    sweeps = alignment().get_retinotopy_sweeps(syn.retinotopy_matrix())

    # iteration k is column k-1: sweep 1 covers columns 100-399, its ITI columns 400-499
    assert bounds(sweeps['trial_1']) == (101, 400, 401, 500)
    assert bounds(sweeps['trial_4']) == (1301, 1600, 1601, 1700)
    assert sweeps['trial_2']['virmen_trial_info'] == {'sweep_direction': 90, 'sweep_count': 2, 'world': 3}


def test_sweep_still_running_when_the_session_stopped_is_dropped():
    sweeps = alignment().get_retinotopy_sweeps(syn.retinotopy_matrix())

    assert list(sweeps) == ['trial_1', 'trial_2', 'trial_3', 'trial_4']


def test_last_sweep_is_kept_when_its_iti_was_recorded():
    data = syn.retinotopy_matrix()
    data[12, 1900:] = 1          # fifth sweep ends at column 1899, ITI to the end of the file

    sweeps = alignment().get_retinotopy_sweeps(data)

    assert bounds(sweeps['trial_5']) == (1701, 1900, 1901, 2000)


@pytest.mark.parametrize('changing_row, constant_row', [(11, 8), (8, 11)])   # sweep count, sweep direction
def test_sweeps_with_no_iti_between_them_split_where_the_sweep_changes(changing_row, constant_row):
    data = syn.retinotopy_matrix()
    data[12, 400:500] = 0                                          # no ITI between sweeps 1 and 2
    data[changing_row, 400:500] = data[changing_row, 500]          # sweep 2 now starts at column 400
    data[constant_row, 400:800] = data[constant_row, 399]          # the other row gives no cue

    sweeps = alignment().get_retinotopy_sweeps(data)

    assert bounds(sweeps['trial_1']) == (101, 400, 401, 400)       # empty ITI
    assert bounds(sweeps['trial_2']) == (401, 800, 801, 900)


def test_matrix_with_too_few_rows_is_rejected_with_the_layout_named():
    with pytest.raises(ValueError, match='retinotopy.*13 rows'):
        alignment().get_retinotopy_sweeps(syn.data_matrix(9))


# ---------------------------------------------------------------- aligning to imaging

@pytest.fixture
def retinotopy_imaging():
    virmen_aq, alignment_info = syn.sync_alignment()
    dff, deconv = syn.activity()
    data = {'data': syn.retinotopy_matrix()}
    return alignment().align_virmen_data(dff, deconv, virmen_aq, alignment_info, data, None, 'retinotopy')


def test_retinotopy_aligns_without_a_datacell(retinotopy_imaging):
    assert list(retinotopy_imaging) == ['trial_1', 'trial_2', 'trial_3', 'trial_4']
    trial = retinotopy_imaging['trial_3']
    assert trial['good_trial'] == 1
    assert trial['virmen_trial_info'] == {'sweep_direction': 180, 'sweep_count': 3, 'world': 3}
    assert trial['dff'].shape == (3, 199)
    assert trial['dff'][0, 0] == 451             # iteration 901 falls in frame 451


def test_retinotopy_rows_are_named_by_the_retinotopy_layout(retinotopy_imaging):
    virmen = retinotopy_imaging['trial_1']['movement_in_virmen_time']

    assert list(virmen) == ['x_position', 'y_position', 'view_angle', 'mvData_1', 'mvData_2',
                            'mvData_3', 'current_world', 'sweep_direction', 'bar_pos',
                            'flicker_phase', 'sweep_count', 'in_ITI']
    assert virmen['x_position'][0] == 10100 and virmen['mvData_3'][0] == 60100
    assert virmen['bar_pos'][0] == 90100 and virmen['flicker_phase'][0] == 100100


def test_retinotopy_trial_holds_exactly_one_sweep_and_its_iti(retinotopy_imaging):
    virmen = retinotopy_imaging['trial_1']['movement_in_virmen_time']

    assert len(virmen['bar_pos']) == 400 and virmen['bar_pos'][-1] == 90499
    np.testing.assert_array_equal(virmen['sweep_count'], np.ones(400))
    np.testing.assert_array_equal(virmen['in_ITI'], np.r_[np.zeros(300), np.ones(100)])


def test_retinotopy_stimulus_is_resampled_to_imaging_frames(retinotopy_imaging):
    imaging_time = retinotopy_imaging['trial_1']['movement_in_imaging_time']

    assert len(imaging_time['bar_pos']) == 199
    np.testing.assert_array_equal(imaging_time['bar_pos'][:3], [90100, 90102, 90104])
    assert imaging_time['in_ITI'][149] == 0 and imaging_time['in_ITI'][150] == 1
    assert set(imaging_time) == set(retinotopy_imaging['trial_1']['movement_in_virmen_time'])


# ---------------------------------------------------------------- behavior only

def test_behavior_only_alignment_cuts_retinotopy_sweeps():
    virmen_aq, _ = syn.sync_alignment()
    data = {'data': syn.retinotopy_matrix()}

    behavior = alignment().align_virmen_data_behavior_only(virmen_aq, data, None, task='retinotopy')

    assert list(behavior) == ['trial_1', 'trial_2', 'trial_3', 'trial_4']
    t1 = behavior['trial_1']
    assert t1['virmen_trial_info'] == {'sweep_direction': 0, 'sweep_count': 1, 'world': 3}
    assert t1['good_trial'] == 1
    assert t1['it_times'][0] == 10100 and t1['it_times'][-1] == 50000
    assert t1['movement_in_virmen_time']['bar_pos'][0] == 90100


def test_behavior_only_alignment_uses_the_mit_layout_when_asked():
    virmen_aq, _ = syn.sync_alignment()
    data = {'data': syn.data_matrix(12)}

    behavior = alignment().align_virmen_data_behavior_only(virmen_aq, data, syn.tmaze_datacell(), task='MIT')

    assert behavior['trial_1']['movement_in_virmen_time']['cuePos'][0] == 70101


# ---------------------------------------------------------------- loading

def test_retinotopy_file_loads_without_a_cell_file(tmp_path):
    savemat(tmp_path / 'AGKN-8-3L_261208_retino.mat', {'data': syn.retinotopy_matrix()})
    info = {'virmen_base': str(tmp_path / 'AGKN-8-3L_261208_retino')}

    dataCell, data = alignment().load_virmen_data(info, task='retinotopy')

    assert dataCell is None
    assert data['data'].shape == (13, 2000)
