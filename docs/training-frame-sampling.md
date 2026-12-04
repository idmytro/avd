# Frame sampling for detector training

**Decision.** For the first run we sample about **83 training frames**. The rate is set separately for each clip, based on how often the vehicles in the frame and the viewing angle change.

| Clip | Duration | Sampling rate | Estimate for train | Why this rate |
| --- | ---: | --- | ---: | --- |
| A | 19.2 s | 1 frame per second | 15–16 | Lowest training priority. Sparse sampling keeps examples of very small vehicles seen from above. |
| B | 31.3 s | 1 frame per 2 seconds | ~16 | The camera follows the same pair of vehicles. Dense sampling would add many similar frames. |
| C | 16.9 s | 2 frames per second | ~27 | Cars and trucks keep changing on the highway. A half-second interval helps catch short passes and limits the number of similar frames. |
| D | 24.5 s | 1 frame per second | 24–25 | Many vehicles are stationary. We sample frames at different scales and keep examples of moving traffic. |

## How we apply the sampling

First we fix the [training and validation split](train-validation-split.md) and check the passes at its boundaries. The estimate in the table assumes that about 80% of the duration of A and C goes into train. For D we count the sampling moments of the source frames from which the training region is taken. We will determine the exact number of images after the cuts and crops.

After the first sampling, we check which episodes remain between the selected frames. We add individual frames if the sampling missed a whole pass, a very small vehicle, or a noticeable occlusion between vehicles. If we want to try denser sampling in A and C, we will compare it on the same model with COCO weights and on the same validation set. We will look separately at the recall on small vehicles in A and on the traffic stream in C.
