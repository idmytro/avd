# Vehicle annotation rules

We use a single `vehicle` class for cars, vans, buses, trucks, tractor units, and road trailers. Stationary and moving vehicles are labeled by the same rules. These rules apply to training, validation, and final evaluation.

## Vehicles, trucks, and trailers

| What is visible in the frame | How we label it |
| --- | --- |
| Car, pickup, or van with a drawbar trailer | Two `vehicle` boxes, one for the vehicle and one for the trailer. The thin drawbar of a coupled trailer may be left out of the boxes. |
| Tractor unit with a semitrailer | One `vehicle` box for the whole combination. |
| Truck with a drawbar trailer and a visible gap | Two `vehicle` boxes, one for the truck and one for the trailer. |
| Truck with a body on a shared chassis | One `vehicle` box for the cab and body. |
| Detached road trailer or semitrailer | One `vehicle` box along the visible edges of the trailer, including the drawbar if visible. |
| Only a trailer or semitrailer is visible | One `vehicle` box on the visible part, if the object can be confidently identified as a road trailer. |

Boxes follow the visible edges of objects. If auto-labeling merged a vehicle and a distinguishable drawbar trailer, we split the shared box in two during review. We do not split a tractor unit with a semitrailer.

For distant objects, we split into two boxes only if the boundary can be shown on the current frame and the trailer is visible on it or on neighboring frames. If the trailer is too small and its edges cannot be drawn, we put one box around everything. If it is hard to tell a trailer from a container, we look at neighboring frames for wheels, a chassis, or a coupling.

## Motorcycles

Motorcycles, scooters, and covered motor tricycles stay in the frame without boxes, as do bicycles and pedestrians. During review we remove boxes that auto-labeling put on these objects. For example, a frame with two cars and five motorcycles keeps two `vehicle` boxes.

Frames with only motorcycles may stay in training with empty labels as negative examples. During evaluation, a detection on a motorcycle without a corresponding `vehicle` box counts as false.
