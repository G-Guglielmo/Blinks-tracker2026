# Blinks-tracker2026
An algorithm to detect human eyeblinks-related features remotely


This repository cointains a version updated to 2026 of the code issued in 2023 to tracks blinks using eye aspect ratio extracted from videos

More specifically, in this repository you will find:

1.A Jupyter Notebook demonstrating how to extract Eye Aspect Ratio (EAR) from videos and calculate blink-related features using the implemented functions.

2.A test file (EAR_test_2.csv) to test and visualise the extraction of blink-related features.

3.A Python file (.py) containing all the functions required to extract blink-related features.

When using this code please refer to the following article: "Guglielmo, G., Klincewicz, M., Huis in 't Veld, E., Spronck, P. Tracking Early Differences in Tetris Performance using Eye Aspect Ratio Extracted Blinks. (2023). IEEE Transactions on Games"

Major changes in this updated 2026 version include:

1)Missing EAR value interpolation: An interpolation function has been implemented to reconstruct missing EAR measurements and account for skipped frames. Cubic spline interpolation is used when sufficient valid observations are available, with linear interpolation as a fallback for shorter recordings. Leading and trailing missing values are not extrapolated.

2)Real-time video collection interruption: An additional e command has been implemented to interrupt video collection in real time.

3)FPS-independent blink detection: The blink detection and validation functions have been updated to accept the recording frame rate (FPS) as an input parameter. This allows blink-duration and inter-blink interval thresholds, expressed in seconds, to be converted automatically into the corresponding number of frames.

4)Blink-interval feature extraction: Blink-interval-related features are calculated using the non-blink intervals between the first and last detected blink, excluding incomplete intervals at the beginning and end of the recording.

5)Segment extraction: now it is possible to add start_frame and end_frame to extract blinks from specific areas of interests.

Lastly, the number of blinks detected at 30 fps and the parameters used to extract blinks are the same as the previous version of this algorithm. 

The algorithm is implemented using the following versions of these python libraries:

OpenCV: 4.10.0.84, CVZone: 2.0.0, NumPy: 2.5.5, Pandas: 3.1.2, Matplotlib: 3.11.2, Scikit-learn: 1.10.0, More-itertools:10.1.0, SciPy: 1.18.1
