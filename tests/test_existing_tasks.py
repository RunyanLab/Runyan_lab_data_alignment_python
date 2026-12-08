"""Pins what the aligner already does for the T-maze (task=None) and MIT layouts."""
import numpy as np
import pytest

import synthetic_session as syn
from process_neural_data import alignment


@pytest.fixture
def session():
    virmen_aq, alignment_info = syn.sync_alignment()
    dff, deconv = syn.activity()
    return virmen_aq, alignment_info, dff, deconv, syn.tmaze_datacell()


def align(session, n_rows, task):
    virmen_aq, alignment_info, dff, deconv, cell = session
    data = {'data': syn.data_matrix(n_rows)}
    return alignment().align_virmen_data(dff, deconv, virmen_aq, alignment_info, data, cell, task)


def test_tmaze_trials_come_from_datacell_start_and_stop_times(session):
    imaging = align(session, 9, None)

    assert list(imaging) == ['trial_1', 'trial_2', 'trial_3']   # last dataCell trial has no next start
    t2 = imaging['trial_2']
    assert (t2['start_it'], t2['end_it'], t2['iti_start_it'], t2['iti_end_it']) == (401, 600, 601, 700)
    assert t2['virmen_trial_info'] == {
        'correct': 0, 'left_turn': 1, 'condition': 2, 'iti_correct': 2, 'iti_incorrect': 4}
    assert t2['good_trial'] == 1


def test_tmaze_rows_are_named_by_the_standard_layout(session):
    virmen = align(session, 9, None)['trial_1']['movement_in_virmen_time']

    assert list(virmen) == ['y_position', 'x_position', 'view_angle', 'x_velocity',
                            'y_velocity', 'cw', 'is_reward', 'in_ITI']
    first = {key: values[0] for key, values in virmen.items()}
    assert first == {'y_position': 20101, 'x_position': 10101, 'view_angle': 30101,
                     'x_velocity': 40101, 'y_velocity': 50101, 'cw': 60101,
                     'is_reward': 70101, 'in_ITI': 80101}
    assert virmen['y_position'][-1] == 20400 and len(virmen['y_position']) == 300


def test_tmaze_imaging_time_takes_the_first_iteration_of_each_frame(session):
    trial = align(session, 9, None)['trial_1']
    imaging_time = trial['movement_in_imaging_time']

    assert trial['dff'].shape == (3, 149)
    assert trial['dff'][1, 0] == 1051            # neuron 1, frame 51
    assert trial['relative_frames'][0] == 51 and trial['relative_frames'][-1] == 200
    assert list(imaging_time) == ['y_position', 'x_position', 'y_velocity', 'x_velocity',
                                  'view_angle', 'is_reward', 'in_ITI', 'pure_tones']
    np.testing.assert_array_equal(imaging_time['y_position'][:3], [20101, 20103, 20105])
    np.testing.assert_array_equal(imaging_time['pure_tones'], np.zeros(149))


def test_mit_rows_are_named_by_the_mit_layout(session):
    trial = align(session, 12, 'MIT')['trial_1']
    virmen, imaging_time = trial['movement_in_virmen_time'], trial['movement_in_imaging_time']

    keys = ['x_position', 'y_position', 'view_angle', 'mvData_1', 'mvData_2', 'mvData_3',
            'cuePos', 'is_reward', 'in_ITI', 'ball_center']
    assert list(virmen) == keys and list(imaging_time) == keys
    first = {key: values[0] for key, values in virmen.items()}
    assert first == {'x_position': 10101, 'y_position': 20101, 'view_angle': 30101,
                     'mvData_1': 40101, 'mvData_2': 50101, 'mvData_3': 60101, 'cuePos': 70101,
                     'is_reward': 80101, 'in_ITI': 90101, 'ball_center': 100101}
    np.testing.assert_array_equal(imaging_time['cuePos'][:3], [70101, 70103, 70105])


def test_behavior_only_tmaze_trials_carry_sync_sample_times(session):
    virmen_aq, _, _, _, cell = session
    data = {'data': syn.data_matrix(9)}

    behavior = alignment().align_virmen_data_behavior_only(virmen_aq, data, cell)

    t1 = behavior['trial_1']
    assert t1['virmen_trial_info'] == {'correct': 1, 'left_turn': 0, 'condition': 1}
    assert t1['good_trial'] == 1 and t1['file_num'] == 0
    assert t1['it_times'][0] == 10100 and t1['it_times'][-1] == 40000
    assert t1['movement_in_virmen_time']['y_position'][0] == 20101
