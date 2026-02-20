#!/usr/bin/env python3
"""
AirSimNH GPS-Denied Obstacle Avoidance Demo
Drone takes off, flies down the street, detects parked cars using depth camera, avoids them
Run AirSimNH.exe first, then run this script
"""

import airsim
import time
import numpy as np
import cv2

# Connect to AirSim
print("Connecting to AirSimNH...")
client = airsim.MultirotorClient()
client.confirmConnection()
print("Connected!")

client.enableApiControl(True)
client.armDisarm(True)

# ── TAKEOFF ──────────────────────────────────────────────────────────────────
print("Taking off...")
client.takeoffAsync().join()
time.sleep(2)

# Climb to 4.5 ft (about 1.4 meters)
print("Climbing to 4.5 ft...")
client.moveToZAsync(-1.4, 1).join()
time.sleep(2)
print("Hovering at 4.5 ft for 3 seconds...")
time.sleep(3)

# ── FLY DOWN THE STREET WITH OBSTACLE DETECTION ──────────────────────────────
print("Flying down the street toward parked cars...")

def get_depth_image():
    try:
        responses = client.simGetImages([
            airsim.ImageRequest("0", airsim.ImageType.DepthPlanar, True)
        ], vehicle_name="Drone1")
        if responses and len(responses) > 0:
            return airsim.get_pfm_array(responses[0])
    except:
        return None
    return None

def obstacle_ahead(depth_img, threshold_meters=10.0):
    """
    Check if obstacle is within threshold distance ahead.
    Looks at the center column of the depth image.
    Returns True if obstacle detected, and the minimum distance.
    """
    if depth_img is None:
        return False, 999
    h, w = depth_img.shape
    # Check center 30% of image width
    center_region = depth_img[:, int(w*0.35):int(w*0.65)]
    min_dist = np.nanmin(center_region)
    return min_dist < threshold_meters, min_dist

# Fly forward in steps, checking for obstacles
max_forward = 30.0   # meters to travel
step_size   = 0.5    # meters per step
current_x   = 0.0
cooldown    = 0  # frames to wait after an avoidance before detecting again

while current_x < max_forward:
    try:
        depth = get_depth_image()
        detected, dist = obstacle_ahead(depth, threshold_meters=10.0)
    except Exception as e:
        print(f"Sensor error: {e} — continuing")
        detected, dist = False, 999

    if detected and cooldown == 0:
        print(f"OBSTACLE DETECTED at {dist:.1f}m! Initiating avoidance...")

        try:
            # Stop
            client.moveByVelocityAsync(0, 0, 0, 1).join()
            time.sleep(1)
            print("Processing obstacle detection...")
            time.sleep(2)

            # Sidestep RIGHT using velocity (2 sec = ~4 meters right)
            print("Sidestepping right to clear obstacle...")
            client.moveByVelocityAsync(0, 3, 0, 2).join()
            time.sleep(0.5)

            # Continue forward past obstacle (3 sec = ~6 meters forward)
            print("Passing obstacle...")
            client.moveByVelocityAsync(2, 0, 0, 3).join()
            time.sleep(0.5)

            current_x += 6.0
            cooldown = 20  # wait 20 steps before detecting again
            print("Obstacle cleared!")

        except Exception as e:
            print(f"Avoidance error: {e} — resetting")
            time.sleep(2)

    else:
        try:
            client.moveByVelocityAsync(2, 0, 0, 1).join()
        except Exception as e:
            print(f"Move error: {e} — retrying")
            time.sleep(1)
            continue

        current_x += step_size
        if cooldown > 0:
            cooldown -= 1
        if int(current_x) % 5 == 0:
            print(f"Flying... {current_x:.0f}m traveled, nearest object: {dist:.1f}m")

# ── RETURN HOME ───────────────────────────────────────────────────────────────
print("Returning to home position...")
client.moveToPositionAsync(0, 0, -1.4, 3).join()
time.sleep(2)

# ── LAND ──────────────────────────────────────────────────────────────────────
print("Landing...")
client.landAsync().join()
time.sleep(2)

client.armDisarm(False)
client.enableApiControl(False)
print("Mission complete!")
