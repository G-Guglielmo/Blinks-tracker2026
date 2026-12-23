# Blinks-tracker2026
An algorithm to detect human eyeblinks-related features remotely


This repository cointains a version updated to 2026 of the code issued in 2023 to tracks blinks using eye aspect ratio extracted from videos

This repository contains:

A)A notebook showing how to extract EAR from videos and extract blinks-based features with the implemented functions
B)A test file (EAR_test_2.csv) to test and visualize how blinks-based features are extracted
C)A .py file cointaining all the function needed to extract blinks-based features

When using this code please refer to the following article: "Guglielmo, G., Klincewicz, M., Huis in 't Veld, E., Spronck, P. Tracking Early Differences in Tetris Performance using Eye Aspect Ratio Extracted Blinks. (2023). IEEE Transactions on Games"

Major changes in this updated 2026 version include:

1)Missing EAR value interpolation: An interpolation function has been implemented to reconstruct missing EAR measurements and account for skipped frames. Cubic spline interpolation is used when sufficient valid observations are available, with linear interpolation as a fallback for shorter recordings. Leading and trailing missing values are not extrapolated.
2)Real-time video collection interruption: An additional e command has been implemented to interrupt video collection in real time.
3)FPS-independent blink detection: The blink detection and validation functions have been updated to accept the recording frame rate (FPS) as an input parameter. This allows blink-duration and inter-blink interval thresholds, expressed in seconds, to be converted automatically into the corresponding number of frames.
4)Temporal validation of blink events: Additional validation steps are used to group consecutive detected frames, assess blink durations (approximately 50–500 ms), and enforce a minimum interval between consecutive blink events (greater than 100 ms).
Blink-interval feature extraction: Blink-interval-related features are calculated using the non-blink intervals between the first and last detected blink, excluding incomplete intervals at the beginning and end of the recording.

Lastly, the number of blinks detected at 30 fps and the parameters used to extract blinks are the same as the previous version of this algorithm. 
