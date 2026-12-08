# **Runyan_lab_data_alignment_python**
A python based version of the neural and behavioral data alignment process for the Runyan lab

## **Purpose of the Processing Pipeline**
This pipeline processes 2-photon calcium imaging data and combines the imaging data with VIRMEN behavioral information into an aligned and trialized datastructure. 
Delta F/F is calculated on rawF traces from Suite2p, and the Delta F/F traces are then deconvolved. 
Alignment of the imaging frames and the VIRMEN trials is achieved through sync information recorded by ClampX. 

## **Installation Instructions**
#### Make sure to clone the MAIN branch in the RunyanLab Organization
##### For Windows
git clone https://github.com/RunyanLab/Runyan_lab_data_alignment_python.git

cd Runyan_lab_data_alignment_python

conda env create -f windows_environment.yml

##### For Mac
git clone https://github.com/RunyanLab/Runyan_lab_data_alignment_python.git

cd Runyan_lab_data_alignment_python

conda env create -f mac_environment.yml

## **Experimental Set up**
#### VIRMEN Behavioral set up 
- This pipeline is built to be used with behavioral data collected with the VIRMEN package in MATLAB. 
- See VIRMEN Github for more information. https://github.com/RunyanLab/VIRMEN_runyanlab 

#### 2-photon imaging
- This pipeline is built to be used with 2photon calcium imaging. It should be generalizable for varying framerates as well as window sizes.
- It has been extensively tested with 512x512 images acquired with a framerate of 30Hz. 

#### Clampx or Wavesurfer
- To align imaging frames with VIRMEN data, the y-galvo of the imaging laser and the VIRMEN iterations outputted by VIRMEN need to be recorded at a common sampling rate. 
- We achieve this by recording both of those data streams in ClampX at 10kHz when imaging at 30Hz. 
- This pipeline should work for both Clampx and wavesurfer files, but it is optmized for clampx files. 


## **Preprocessing Steps**
#### Conversion to TIFs
- Suite2p requires specific input formats to work. Our imaging set up generates raw imagins files which must be first converted to TIFs using Prairieview before running Suite2p


#### Suite2p processing & cell selection 
- This pipeline is written to access the outputs of suite2p. 
- For the exact version of suite2p it has been tested with see https://github.com/RunyanLab/Runyan_lab_suite2p_installation



## **Main processing Script**
#### Dataset specific values
- In this section set the appropriate values for each dataset
- This format works only with specific saving conventions. 
- Processed data should be stored in \\Server\Experimenter_Name\ProcessedData\Mouse\YYYY-MM-DD
- Sync data should be stored in \\Server\Experimenter_Name\ClampX\Mouse\YYYY-MM-DD or \\Server\Experimenter Name\Mouse\ClampX
- VIRMEN data should be stored in \\Server\Experimenter_Name\Mouse\VIRMEN


#### Df/f and Deconvolution
- Df/f is calculated with a rolling window on the rawF traces from suite2p. 
- Deconvolution is computed with the OASIS algorithm.
- The deconvolution class computes dF/F by subtracting and dividing by the 8th percentile baseline from a window of ~30 seconds (the size parameter) around each frame.
- It then deconvolves these dF/F signals using the OASIS toolbox with the AR1 FOOPSI algorithm.
- The decay kinetics used by OASIS can be set to match your indicator; see *Choosing tau for your GCaMP variant* below.
- The code also loads and preprocesses imaging data from suite2p outputs; applies a neuropil correction (subtracting 0.7 * Fneu from F); z-scores the dF/F values
- The class also contains optimized functions using Numba's JIT compilation for parallel processing of percentile calculations, making it computationally efficient for large datasets.

#### Choosing tau for your GCaMP variant
`deconv.decovolve(dff, tau=None, fs=30)` takes two kinetics settings:
- **tau**: the indicator's fluorescence decay time constant, in seconds.
- **fs**: the imaging frame rate, in Hz (only used when `tau` is given).

OASIS does not take tau directly. The code converts it to the AR1 coefficient `g`, the fraction of fluorescence remaining one frame later: `g = exp(-1 / (tau * fs))`.

| Indicator | tau (s) | g at 30 Hz | Source |
|---|---|---|---|
| GCaMP6f | 0.7 | 0.953 | Suite2p recommendation |
| GCaMP6m | 1.0 | 0.967 | Suite2p recommendation |
| GCaMP6s | 1.25 - 1.5 | 0.974 - 0.978 | Suite2p recommendation |
| jGCaMP7f | ~0.26 | 0.880 | Janelia half-decay, 182 ms |
| jGCaMP8f | ~0.10 | 0.717 | Janelia half-decay, 67 ms |
| jGCaMP8m | ~0.17 | 0.822 | Janelia half-decay, 118 ms |
| jGCaMP8s | ~0.44 | 0.927 | Janelia half-decay, 307 ms |

- The GCaMP6 values are the ones [Suite2p recommends](https://suite2p.readthedocs.io/en/latest/parameters/) for its own deconvolution.
- The jGCaMP7f and jGCaMP8 values are converted from half-decay times in the [Janelia cultured-neuron screen](https://www.janelia.org/jgcamp8-calcium-indicators) (`tau = t_half / ln 2`). Decay in vivo is usually slower, so treat these as starting points rather than settled values.
- `tau=None` (the default) keeps the original behaviour: the decay is estimated separately for each neuron from its own trace. The value used for each neuron is returned as `dff_interp`; convert it back with `tau = -1 / (fs * ln(g))` to see what kinetics the data implied before fixing a value.
- Example for GCaMP6s imaged at 30 Hz: `deconv.decovolve(dff, tau=1.25, fs=30)`.
- Changing tau rescales the deconvolved event amplitudes, so recheck any amplitude threshold applied downstream.

#### Virmen trial alignment
- Alignment of VIRMEN trials with imaging frames is achieved by the VIRMEN iterations recorded in ClampX. 
- A VIRMEN iteration of value -1 is outputted for every iteration of the runtime code, and behavioral data is saved for each loop iteration. 
- Every 10k iterations a positive peak of height equivalent to 10k * pos peak number. 
- The absolute index of each iteration is then calculated by referencing their distance from the two surrounding positive peaks. 

- Imaging frame times come from peaks in the y-galvo signal. Each TSeries' frame count is read from its Bruker `.xml` (one `<Frame>` per frame), so both single-page TIFs (one file per frame) and multi-page OME-TIFs (many frames per file) are handled.
- `align_virmen_data` checks that the total number of frame times matches the number of frames in the suite2p traces and raises an error if they differ (`check_frames=False` skips the check).

#### Task layouts (`task`)
- The rows of the VIRMEN `data` matrix differ between tasks. `alignment.VIRMEN_LAYOUTS` in `process_neural_data.py` names the rows for each one, and `task` picks the layout in `align_virmen_data` and `align_virmen_data_behavior_only`:
  - `None`: standard T-maze layout (9 rows)
  - `'MIT'`: MIT_Pilot layout (12 rows)
  - `'retinotopy'`: drifting-bar retinotopy layout (13 rows)
- To support another task, add its row map to `VIRMEN_LAYOUTS` and pass its name as `task`.

#### Retinotopy sessions
- To run or try this, use `retinotopy_alignment.ipynb` (see "Testing the retinotopy alignment" below). The code block here shows the calls it makes.
- Retinotopy runs save `[rem(now,1) vr.position([1:2,4]) mvData(1:3) vr.currentWorld vr.sweepDirection vr.barPos vr.flickerPhase vr.sweepCount vr.inITI]` on each iteration and have no `_Cell.mat`.
- With `task='retinotopy'` each trial is **one bar sweep plus the ITI after it**, cut from the `sweepCount` and `inITI` rows of the matrix (`get_retinotopy_sweeps`). A new sweep starts where `inITI` drops to 0, or where `sweepCount` / `sweepDirection` changes while the bar is on screen. A sweep still running when VIRMEN was stopped is left out. The number of sweeps per direction and their lengths are printed so they can be checked against the stimulus protocol.
- `virmen_trial_info` holds `sweep_direction`, `sweep_count` and `world`. `movement_in_virmen_time` and `movement_in_imaging_time` hold `x_position`, `y_position`, `view_angle`, `mvData_1-3`, `current_world`, `sweep_direction`, `bar_pos`, `flicker_phase`, `sweep_count` and `in_ITI`.
- A retinotopy run usually shares its date folder with a task run. Name its TSeries folder(s) and sync file(s) so only those are aligned, and point `virmen_base` at the retinotopy `.mat`:

```python
retinotopy_tseries = ['TSeries-12082026-1105-003']     # TSeries folder(s) of the retinotopy run
retinotopy_sync = ['2026_12_08_0003.abf']              # sync file(s) recorded with them
info['virmen_base'] = f'{virmen_folder}/AGKN-8-3L_261208_retinotopy'   # retinotopy .mat, without '.mat'

# Frames of the retinotopy run inside the suite2p traces
# (skip if suite2p was run on the retinotopy TSeries alone)
start, stop = align.tseries_frame_range(info['imaging_base_path'], retinotopy_tseries)
dff, deconv = activity['dff'][:, start:stop], activity['deconv'][:, start:stop]

dataCell, data = align.load_virmen_data(info, task='retinotopy')          # dataCell is None
virmen_acq = align.align_virmen_iterations_to_digidata(info['sync_base_path'], info['virmen_channel'],
                                                       sync_files=retinotopy_sync)
alignment_info = align.get_frame_times_parallel(info['imaging_base_path'], info['sync_base_path'],
                                                info['galvo_channel'], plot_on=1,
                                                tseries_folders=retinotopy_tseries, sync_files=retinotopy_sync)
imaging = align.align_virmen_data(dff, deconv, virmen_acq, alignment_info, data, dataCell, 'retinotopy')
```

- `tseries_frame_range` assumes suite2p concatenated every TSeries of the date folder in sorted order.
- `relative_frames` and `z_dff` are relative to the traces passed in, so here they refer to the retinotopy frames only. Add `start` to `relative_frames` to index the full-session traces.
- The task run of the same session is aligned the same way: pass its own `tseries_folders` and `sync_files`, and slice the traces with its own `tseries_frame_range`.
- Save the retinotopy structure under its own file name. `save_imaging_data` in the notebooks always writes `imaging_data.pkl` and would overwrite the task run's file.

#### Testing the retinotopy alignment
There are two ways to test it: the automated tests (no lab data, about 10 seconds) and the retinotopy notebook (demo or real session).

**1. Automated tests.** From the repo folder, in the conda environment:

```
conda activate neural_analysis
pip install pytest        # only if pytest is not installed yet
python -m pytest tests -v
```

All 26 tests should pass. The files to read or change:
- `tests/test_retinotopy.py`: cutting the matrix into sweeps, the retinotopy row names, resampling the stimulus to imaging frames, loading a `.mat` with no `_Cell.mat`. Run it alone with `python -m pytest tests/test_retinotopy.py -v`.
- `tests/test_retinotopy_end_to_end.py`: a retinotopy run that shares a session with a task run, taken from files on disk through the whole pipeline.
- `tests/test_file_selection.py`: `tseries_folders`, `sync_files` and `tseries_frame_range`.
- `tests/test_existing_tasks.py`: checks that the T-maze and MIT alignment still give the same output as before.
- `tests/synthetic_session.py`: builds the synthetic sessions. Edit `retinotopy_matrix()` to try a different sweep protocol.

**2. The retinotopy notebook, `retinotopy_alignment.ipynb`.** It aligns one retinotopy run, shows a table and a plot of the sweeps, and saves to `retinotopy_imaging_data.pkl` (the task run's `imaging_data.pkl` is not touched).
- Without lab data: set `DEMO = True` in section 2 and run all cells. It builds a small synthetic session with 8 complete sweeps and should report `8 / 8 sweeps aligned to imaging frames`.
- On a real session: first run suite2p and Sections 0-1 of `processing_main.ipynb` so `all_activity_py.pkl` exists. Then fill in section 1 of the notebook (mouse, date, the retinotopy TSeries folder, sync file and `.mat`) and run all cells. The `task_or_retinotopy` cell of `processing_main.ipynb` is not needed: the notebook finds the retinotopy frames itself.
- Check that:
  - the printed `Retinotopy: N sweeps, per direction {...}` matches the stimulus protocol you ran,
  - every sweep is a good trial and sweeps of one direction have about the same number of frames,
  - in the plot the bar crosses the screen once per sweep and sweeps of the same direction overlap.

#### Troubleshooting: few or no trials aligned
- **Frame count mismatch error / `0 / N trials aligned`**: compare the per-sweep `frames` printed by `get_frame_times_parallel` with the frame counts in each TSeries `.xml` and with suite2p's `ops['nframes']`. These three should agree.
  - Very small frame counts (e.g. 5 per sweep) mean frames were counted from TIF files instead of the XML. Multi-page OME-TIFs hold ~1000 frames per file.
  - A warning that fewer galvo frames were detected than imaging frames usually means the wrong `galvo_channel` or a noisy galvo signal.
- **Blocks of consecutive trials not aligned**: expected when ClampX keeps recording after imaging stops (or VIRMEN starts before the first recording). Those trials have no imaging and get `good_trial = 0`. Compare each ABF's duration with frames / frame rate to confirm.
- **`Read-only file system: '//runyan-fs-01...'` on Mac**: the UNC path only works on Windows. On Mac connect to `smb://runyan-fs-01.bns.pitt.edu/<share>` and use `/Volumes/<share>`.

#### Optional behavior only alignment with clampx
- Option to align VIRMEN trials without imaging frames.
- This can be helpful when troubleshooting alignment issues or to check and see if a dataset will align before image processing has finished. 


## **Outputs and Saved Data**
#### deconv & df/f
- **deconvsig**: deconvolved dff signal. ndArray with shape of [Neurons X Frames]
  
- **dff**: processed F trace. ndArray with shape of [Neurons X Frames]
  
- **z_dff**: Z-scored version of the dff trace. ndArray with shape of [Neurons x Frames]
  
- **celi**: The suite2p indexes relative to their index within the dff array. [1 X number of Cells]  

#### Alignment info
- **Alignment_info**: contains the alignment data such as frame times and sync files used. Optional output to save. Dict of shape [1 x number of acquisitions
  - **keys:**
    -  _imaging_id_ - file name of acquisition
    -  _sync_id_ - file name of sync acquisition
    -  _sync_sampling_rate_ (Hz)
    -  _frame_times_ - time of each frame in pclamp time
    -  _sync_data_ - imaging y-galvo voltage trace  

#### Aligned Trials
- **imaging**: trialized dict containing behavior and imaging data (if it exists) for each VIRMEN trial of the session of shape [1 x number of Trials]
  - **keys for imaging['Trial_n']:**
    -   _start_it_ - starting VIRMEN iteration for trial n
    -   _end_it_ - ending VIRMEN iteration for trial n
    -   _iti_start_it_ - first VIRMEN iteration in the ITI
    -   _iti_end_it_ - last VIRMEN iteration in the ITI
    -   _virmen_trial_info_ - trial conditions (left vs right), choice, and reward
    -   _dff_ - dff matrix for frames of trial n [neurons x frames]
    -   _z_dff_ - z-scored dff matrix for frames of trial n [neurons x frames]
    -   _deconv_ - deconv matrix for frames of trial n [neurons x frames]
    -   _relative_frames_ - frame indexes relative to concatinated matrix of all acquisitions
    -   _file_num_ - acquisition number that contains trial n
    -   _movement_in_virmen_time_ - movement and view angle in VIRMEN time (~60Hz)
    -   _frame_id_ - frame index relative to the frames in the current acquisition. (1-frames in an acquisition)
    -   _movement_in_imaging_time_ - movement and view angle in imaging time (~30Hz)
    -   _good_trial_ - 1 for a trial that has frames for the full length of the trial, 0 if part of the trial was not imaged

- **imaged_trials**: List of trials that have imaging data of shape [1 x number of Trials]

#### Behavior 
- **Behavior**: trialized dict containing behavior information for each VIRMEN trial of shape [1 x number of Trials]
    
     




