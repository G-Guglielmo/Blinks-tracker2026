import cv2
from cvzone.FaceMeshModule import FaceMeshDetector
from cvzone.PlotModule import LivePlot
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
import more_itertools as mit
from scipy import stats
from scipy.interpolate import CubicSpline

def interpolate_missing_ear(data, column='EAR_Avg', frame_column='Frame'):
    """
    Reconstruct missing EAR measurements using cubic spline interpolation.

    Missing frame numbers are also inserted when a Frame column is provided.
    Only internal missing values are interpolated; leading and trailing
    missing values remain NaN to avoid extrapolation.
    """

    data = data.copy()

    if column not in data.columns:
        raise ValueError(f"Column '{column}' not found in data.")

    # Use the frame numbers as the interpolation coordinates.
    if frame_column in data.columns:
        data[frame_column] = pd.to_numeric(
            data[frame_column], errors='coerce'
        )

        if data[frame_column].isna().any():
            raise ValueError("Frame numbers cannot contain missing values.")

        data = data.sort_values(frame_column).reset_index(drop=True)

        if data[frame_column].duplicated().any():
            raise ValueError("Frame numbers must be unique.")

        frames = data[frame_column].to_numpy(dtype=float)
        full_frames = np.arange(
            int(frames.min()), int(frames.max()) + 1
        )

        data = (
            data.set_index(frame_column)
            .reindex(full_frames)
            .rename_axis(frame_column)
            .reset_index()
        )
    else:
        data = data.reset_index(drop=True)
        data[frame_column] = np.arange(len(data))
        frames = data[frame_column].to_numpy(dtype=float)

    data[column] = pd.to_numeric(data[column], errors='coerce')

    values = data[column].to_numpy(dtype=float)
    valid = np.isfinite(values)

    if valid.all() or valid.sum() == 0:
        return data

    if valid.sum() < 2:
        # Not enough information to interpolate missing measurements.
        return data

    # Cubic splines require at least four valid observations.
    if valid.sum() >= 4:
        spline = CubicSpline(
            frames[valid],
            values[valid],
            extrapolate=False
        )
        interpolated = spline(frames)
    else:
        # Linear interpolation is a safe fallback for short recordings.
        interpolated = np.interp(
            frames,
            frames[valid],
            values[valid]
        )

        # Do not extrapolate beyond the available measurements.
        interpolated[frames < frames[valid][0]] = np.nan
        interpolated[frames > frames[valid][-1]] = np.nan

    # Replace only missing measurements, keeping original EAR values.
    missing = ~valid
    data.loc[missing, column] = interpolated[missing]

    return data

# this first function is mostly based on the isolation forest authored by  ARJUN SRIDHAR, ASHEN FERNANDO
# you can find the original code at this link: https://github.com/mi3nts/tobiiBlinkDetection/tree/main/Isolation%20Forest


def isolation_forest(data, fps=30, devs=2.5, roll_window=100,
                     min_blink_duration=0.05,
                     max_blink_duration=0.5): # min_duration and max_duration can be changed based on the fps used for data collection

    # number of standard deviations away from the rolling median

    # size of the rolling window

    # functions to generalize length based on fps.

    min_duration = int(np.ceil(min_blink_duration * fps)) 
    max_duration = int(np.floor(max_blink_duration * fps))  

    if 'EAR_Avg' not in data.columns:
        raise ValueError("Data must contain an 'EAR_Avg' column.")

    data = data.copy().reset_index(drop=True)
    ear = pd.to_numeric(data['EAR_Avg'], errors='coerce')

    if len(data) < 2 or not np.isfinite(ear).any(): # checking for valid data, isolation forest needs at least 2 observations but not reccomended 
        return pd.DataFrame({
            'Frame': np.arange(len(data)),
            'EAR_Avg': ear,
            'Classification': np.zeros(len(data), dtype=int)
        }) # all frames initially receive a zero that is later change into 1 during the identification of outliers

    # Missing EAR values are reconstructed before blink detection. This is for precaution, but it is also applied to the EAR extraction
    if ear.isna().any():
        data = interpolate_missing_ear(data)
        ear = data['EAR_Avg']

    valid = np.isfinite(ear.to_numpy())

    data_np = ear.to_numpy()[valid].reshape(-1, 1)

    if len(data_np) < 2:
        classification = np.zeros(len(data), dtype=int) # another check for isolation forest to be run
    else:
        # pot_outliers will contain points below 2.5 sigma away from rolling EAR_Avg

        rolling = ear.rolling(
            window=roll_window, min_periods=1
        ).median() #miniumum observation to calculate the median for shorter recordings and beginning/ends of arrays and avoids having nan.

        rolling_abs = rolling - devs * stats.median_abs_deviation(
            rolling, nan_policy='omit'
        )

        pot_outliers = ear < rolling_abs
        contam = pot_outliers.sum() / valid.sum()

        # implement isolation forest, contamination optimized using the median
        # Use automatic contamination when no potential outliers are found.
        contamination = (
            min(max(contam, 0.001), 0.5)
            if contam > 0 else 'auto'
        )

        model = IsolationForest(
            n_estimators=100,
            max_samples='auto',
            contamination=contamination,
            random_state=1234
        )

        model.fit(data_np)

        pred = model.predict(data_np)

        # separate outliers (with a score of -1) from normal samples

        isf = np.ones(len(data), dtype=int)
        isf[valid] = pred

    
        outlier_indices = np.where(isf == -1)[0] # retrieve the first element of the tuple therefore the indexes of the outliers

        if len(outlier_indices):
            outlier_values = ear.iloc[outlier_indices]
            selected = outlier_indices[
                outlier_values.to_numpy() < outlier_values.mean()
            ] # this is used to detect outlier that belong only to dips and not peaks which are not blinks
        else:
            selected = np.array([], dtype=int)

        # creates a list of lists that keeps track of groups of consecutive records
        blinks_list_iso = consecutive(selected)

        # counts the number of blinks and where they occur, given there are consecutive records (i.e. duration of the predicted blink)
        # is longer than metric specified by dur

        blinks_iso_grouped = [
            group for group in blinks_list_iso
            if min_duration <= len(group) <= max_duration
        ]

        # flatten the grouped list, to be used for validation
        flat_list = [
            item for group in blinks_iso_grouped for item in group
        ]

        classification = np.zeros(len(data), dtype=int)
        classification[flat_list] = 1

    # return a dataframe/csv with with 'Frame', 'EAR_Avg', 'Classification'

    return pd.DataFrame({
        'Frame': np.arange(len(data)),
        'EAR_Avg': data['EAR_Avg'].to_numpy(),
        'Classification': classification
    })




def consecutive(data, stepsize=1):
    # expect list of frames to be already in order since the frames are given in sorted order (starting from 0)

    data = np.asarray(data)

    if data.size == 0:
        return []

    data = np.sort(np.unique(data))

    return np.split(
        data,
        np.where(np.diff(data) != stepsize)[0] + 1
    )



def interval_checker(file, fps=30, min_interval=0.1):
    # Ensure a minimum interval of 100 ms between consecutive blinks.

    if fps <= 0:
        raise ValueError("FPS must be greater than zero.")

    min_interval_frames = int(np.ceil(min_interval * fps)) + 1 # so it consider at least 4 frames (first number about 100 ms) 

    frames = np.asarray(file, dtype=int)

    if frames.size == 0:
        return []

    frames = np.sort(np.unique(frames))
    groups = consecutive(frames)

    unpacked_numbers = frames.tolist()

    # Compare every consecutive blink group with the following one.
    to_fill = []

    for previous, following in zip(groups[:-1], groups[1:]):

        selected_end = previous[-1]
        selected_beg = following[0]

        # Fill gaps that are shorter than the minimum expected interval.
        if selected_beg - selected_end < min_interval_frames:
            to_fill.extend(range(selected_end, selected_beg))

    # Combine original and reconstructed frames.
    unique = sorted(set(unpacked_numbers + to_fill))

    return unique




def duration_blinks(candidate_lengths, fps=30,
                    min_blink_duration=0.05,
                    max_blink_duration=0.5):
    # Extract the lengths of consecutive frames belonging to blinks.
    # Applied as a double check after controlling for intervals.

    if fps <= 0:
        raise ValueError("FPS must be greater than zero.")

    if len(candidate_lengths) == 0:
        return []

    min_duration = int(np.ceil(min_blink_duration * fps))
    max_duration = int(np.floor(max_blink_duration * fps))

    frames = np.sort(np.unique(np.asarray(candidate_lengths, dtype=int)))
    consec_list = []

    # Group consecutive frames and extract their durations.
    for group in consecutive(frames):
        consec_list.append(len(group))

    durations = [
        duration for duration in consec_list
        if min_duration <= duration <= max_duration
    ]

    return durations


def blink_interval_extr(all_frames, blink_frames):
    # this function extracts the frames not belonging to blinks

    blink_set = set(blink_frames)

    interval_to_clean = sorted(
        frame for frame in all_frames
        if frame not in blink_set
    )

    return interval_to_clean



def blink_frames_finder(lista, fps=30,
                        min_blink_duration=0.05,
                        max_blink_duration=0.5):
    # Finalize the frames belonging to blinks by filtering
    # consecutive groups according to their duration.

    if fps <= 0:
        raise ValueError("FPS must be greater than zero.")

    min_duration = int(np.ceil(min_blink_duration * fps))
    max_duration = int(np.floor(max_blink_duration * fps))

    final_frames = []

    for group in consecutive(lista):

        if min_duration <= len(group) <= max_duration:
            final_frames.append(group)

    flatList = [
        element for innerList in final_frames for element in innerList
    ]

    return flatList
