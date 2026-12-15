# AirSim GPS-Denied Drone Missions

Python autonomy demos for a quadcopter in Microsoft AirSim (AirSimNH neighborhood environment). The drone flies without GPS waypoints from an outside source, senses its surroundings with onboard depth and downward cameras, and lands itself on a visual marker.

**Demo video:** [output.mp4](output.mp4) (about 78 seconds)

## Scripts

### `ai_new.py`: multi-phase mission with vision-based landing

| Phase | What the drone does |
|---|---|
| Start | Takes off to 2.5 m and draws a red-and-yellow landing cross at its start point |
| 1–2 | Veers right toward a utility pole and flies a smooth path around it; checks the depth camera for a pole-like obstacle |
| 3 | Cuts back toward a parked car; uses depth distance and how much of the view is blocked to flag a car-like obstacle |
| 4–5 | Climbs 1 m to fly over the car, then hovers |
| 6–7 | Makes a sharp U-turn and returns along the street corridor |
| 8 | Uses the downward camera to find the cross, centers over it and lands |

**How the landing works:**
1. Grabs a frame from the `bottom_center` camera and converts it to HSV.
2. Masks red and yellow pixels, cleans the mask with morphological open/close and takes the largest contour.
3. Computes the contour's centroid and its offset from the image center.
4. Sends proportional, clamped body-frame velocity commands to center the drone over the cross. If the cross isn't visible, it runs a small search pattern.
5. When the drone is centered and the cross fills enough of the frame, it lands. If the cross isn't found within 35 s, it lands at the start point instead.

### `airsim_obstacle_avoidance-4.py`: reactive obstacle avoidance

The drone flies down the street in 0.5 m steps and checks the center 30% of a planar depth image at each step. When something comes within 10 m, it stops, sidesteps right, passes the obstacle and continues, with a cooldown so it doesn't trigger again right away. At the end of the street it returns home and lands.

## Requirements

- AirSim with the AirSimNH environment (run `AirSimNH.exe` first)
- Python 3 with `airsim`, `numpy` and `opencv-python`
- A multirotor named `Drone1` in `settings.json` (or set `VEHICLE_NAME = ""` in `ai_new.py`)

## Run

```bash
pip install airsim numpy opencv-python
python ai_new.py
```

## Skills shown

Python · AirSim API · depth-camera perception · OpenCV color segmentation · visual servoing · path planning with waypoints · flight-phase state sequencing · fail-safe fallback landing
