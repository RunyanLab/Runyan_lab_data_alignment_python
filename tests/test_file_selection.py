"""Picking a subset of TSeries folders and sync files (e.g. only the retinotopy run of a session)."""
import pytest
from process_neural_data import alignment
from synthetic_session import make_tseries, write_galvo_abf
from synthetic_session import write_iteration_abf

@pytest.fixture
def session(tmp_path):
    """Task run (TSeries-001), retinotopy run (TSeries-002), second task run (TSeries-003)."""
    imaging, sync = tmp_path / 'imaging', tmp_path / 'sync'
    sync.mkdir()
    for name, frames, abf, galvo_peaks in [('TSeries-001', 30, 'a.abf', 35),
                                           ('TSeries-002', 40, 'b.abf', 45),
                                           ('TSeries-003', 20, 'c.abf', 25)]:
        make_tseries(imaging, name, frames)
        write_galvo_abf(sync / abf, galvo_peaks)
    return str(imaging), str(sync)


@pytest.mark.parametrize('method', ['get_frame_times', 'get_frame_times_parallel'])
def test_only_the_named_tseries_and_sync_file_are_paired(session, method):
    imaging, sync = session

    info = getattr(alignment(), method)(imaging, sync, 0, 0,
                                        tseries_folders=['TSeries-002'], sync_files=['b.abf'])

    assert [(a['imaging_id'], a['sync_id'], len(a['frame_times'])) for a in info] == [('TSeries-002', 'b.abf', 40)]


def test_every_tseries_is_paired_when_nothing_is_named(session):
    imaging, sync = session

    info = alignment().get_frame_times_parallel(imaging, sync, 0, 0)

    assert [(a['imaging_id'], a['sync_id'], len(a['frame_times'])) for a in info] == [
        ('TSeries-001', 'a.abf', 30), ('TSeries-002', 'b.abf', 40), ('TSeries-003', 'c.abf', 20)]


def test_naming_a_file_that_is_not_in_the_folder_is_an_error(session):
    imaging, sync = session

    with pytest.raises(ValueError, match='TSeries-007'):
        alignment().get_frame_times_parallel(imaging, sync, 0, 0,
                                             tseries_folders=['TSeries-007'], sync_files=['b.abf'])


def test_virmen_iterations_are_read_only_from_the_named_sync_file(tmp_path):
    write_iteration_abf(tmp_path / 'a.abf', 20500)
    write_iteration_abf(tmp_path / 'b.abf', 21000)

    acquisitions = alignment().align_virmen_iterations_to_digidata(str(tmp_path), 0, sync_files=['b.abf'])

    assert [a['directory'] for a in acquisitions] == ['b.abf']
    assert acquisitions[0]['actual_it_values'][0] == 1
    assert acquisitions[0]['actual_it_values'][-1] == 21000


def test_frame_range_locates_a_run_inside_the_concatenated_suite2p_traces(session):
    imaging, _ = session

    # suite2p saw TSeries-001 (30 frames), TSeries-002 (40), TSeries-003 (20) in that order
    assert alignment().tseries_frame_range(imaging, ['TSeries-002']) == (30, 70)
    assert alignment().tseries_frame_range(imaging, ['TSeries-002', 'TSeries-003']) == (30, 90)


def test_frame_range_refuses_runs_that_are_not_next_to_each_other(session):
    imaging, _ = session

    with pytest.raises(ValueError, match='consecutive'):
        alignment().tseries_frame_range(imaging, ['TSeries-001', 'TSeries-003'])
