import airsim
import numpy as np
import cv2
import time

Z = -2.5
VEHICLE_NAME = "Drone1"   # set to "" if needed

client = airsim.MultirotorClient()
client.confirmConnection()

if VEHICLE_NAME:
    client.enableApiControl(True, vehicle_name=VEHICLE_NAME)
    client.armDisarm(True, vehicle_name=VEHICLE_NAME)
else:
    client.enableApiControl(True)
    client.armDisarm(True)


def f(x):
    return float(x)


def sim_call(fn_named, fn_default):
    return fn_named() if VEHICLE_NAME else fn_default()


def move_to_z(z, speed=2.0):
    sim_call(
        lambda: client.moveToZAsync(f(z), f(speed), vehicle_name=VEHICLE_NAME).join(),
        lambda: client.moveToZAsync(f(z), f(speed)).join(),
    )


def land():
    sim_call(
        lambda: client.landAsync(vehicle_name=VEHICLE_NAME).join(),
        lambda: client.landAsync().join(),
    )


def get_pos():
    state = sim_call(
        lambda: client.getMultirotorState(vehicle_name=VEHICLE_NAME),
        lambda: client.getMultirotorState(),
    )
    return state.kinematics_estimated.position


def move_on_path(points, speed=4.0, timeout=20.0):
    pts = [airsim.Vector3r(f(p[0]), f(p[1]), f(p[2])) for p in points]
    sim_call(
        lambda: client.moveOnPathAsync(
            pts,
            f(speed),
            f(timeout),
            drivetrain=airsim.DrivetrainType.ForwardOnly,
            yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=0.0),
            vehicle_name=VEHICLE_NAME,
        ).join(),
        lambda: client.moveOnPathAsync(
            pts,
            f(speed),
            f(timeout),
            drivetrain=airsim.DrivetrainType.ForwardOnly,
            yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=0.0),
        ).join(),
    )


def get_depth():
    res = client.simGetImages(
        [airsim.ImageRequest("0", airsim.ImageType.DepthPerspective, True)],
        vehicle_name=VEHICLE_NAME if VEHICLE_NAME else ""
    )[0]
    d = np.array(res.image_data_float, dtype=np.float32).reshape(res.height, res.width)
    return np.nan_to_num(d, nan=100.0, posinf=100.0, neginf=100.0)


def center_dist(depth):
    h, w = depth.shape
    c = depth[:, w // 3: 2 * w // 3]
    return float(np.percentile(c, 20))


def broadness(depth, thresh=3.5):
    h, w = depth.shape
    box = depth[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    return float(np.mean(box < thresh))


def draw_red_cross(center_xy=(0.0, 0.0), arm=3.0, box=1.2, z=0.0):
    cx, cy = center_xy

    p1 = airsim.Vector3r(f(cx - arm), f(cy - arm), f(z))
    p2 = airsim.Vector3r(f(cx + arm), f(cy + arm), f(z))
    p3 = airsim.Vector3r(f(cx - arm), f(cy + arm), f(z))
    p4 = airsim.Vector3r(f(cx + arm), f(cy - arm), f(z))

    b1 = airsim.Vector3r(f(cx - box), f(cy - box), f(z))
    b2 = airsim.Vector3r(f(cx + box), f(cy - box), f(z))
    b3 = airsim.Vector3r(f(cx + box), f(cy + box), f(z))
    b4 = airsim.Vector3r(f(cx - box), f(cy + box), f(z))

    client.simPlotLineList(
        [p1, p2, p3, p4],
        color_rgba=[1.0, 0.0, 0.0, 1.0],
        thickness=25.0,
        duration=-1.0,
        is_persistent=True,
    )

    client.simPlotLineStrip(
        [b1, b2, b3, b4, b1],
        color_rgba=[1.0, 1.0, 0.0, 1.0],
        thickness=12.0,
        duration=-1.0,
        is_persistent=True,
    )


def get_bottom_bgr():
    res = client.simGetImages(
        [airsim.ImageRequest("bottom_center", airsim.ImageType.Scene, False, False)],
        vehicle_name=VEHICLE_NAME if VEHICLE_NAME else ""
    )[0]
    if res.width == 0 or res.height == 0:
        return None
    img = np.frombuffer(res.image_data_uint8, dtype=np.uint8)
    return img.reshape(res.height, res.width, 3)


def detect_red_cross():
    img = get_bottom_bgr()
    if img is None:
        return None

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    lower_red1 = np.array([0, 100, 70], dtype=np.uint8)
    upper_red1 = np.array([12, 255, 255], dtype=np.uint8)
    lower_red2 = np.array([170, 100, 70], dtype=np.uint8)
    upper_red2 = np.array([180, 255, 255], dtype=np.uint8)

    lower_yellow = np.array([18, 80, 80], dtype=np.uint8)
    upper_yellow = np.array([42, 255, 255], dtype=np.uint8)

    mask = (
        cv2.inRange(hsv, lower_red1, upper_red1) |
        cv2.inRange(hsv, lower_red2, upper_red2) |
        cv2.inRange(hsv, lower_yellow, upper_yellow)
    )

    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None

    c = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    if area < 150:
        return None

    M = cv2.moments(c)
    if M["m00"] == 0:
        return None

    cx = float(M["m10"] / M["m00"])
    cy = float(M["m01"] / M["m00"])
    h, w = mask.shape[:2]
    return cx, cy, w, h, area


def center_and_land_on_cross(timeout=35.0):
    t0 = time.time()

    move_to_z(-1.8, 1.5)

    while time.time() - t0 < timeout:
        info = detect_red_cross()

        if info is None:
            sim_call(
                lambda: client.moveByVelocityBodyFrameAsync(0.0, 0.35, 0.0, 0.25, vehicle_name=VEHICLE_NAME).join(),
                lambda: client.moveByVelocityBodyFrameAsync(0.0, 0.35, 0.0, 0.25).join(),
            )
            sim_call(
                lambda: client.moveByVelocityBodyFrameAsync(0.35, 0.0, 0.0, 0.25, vehicle_name=VEHICLE_NAME).join(),
                lambda: client.moveByVelocityBodyFrameAsync(0.35, 0.0, 0.0, 0.25).join(),
            )
            sim_call(
                lambda: client.moveByVelocityBodyFrameAsync(0.0, -0.35, 0.0, 0.25, vehicle_name=VEHICLE_NAME).join(),
                lambda: client.moveByVelocityBodyFrameAsync(0.0, -0.35, 0.0, 0.25).join(),
            )
            continue

        cx, cy, w, h, area = info
        ex = (cx - w / 2.0) / (w / 2.0)
        ey = (cy - h / 2.0) / (h / 2.0)

        vx = float(max(-0.4, min(0.4, ey * 0.7)))
        vy = float(max(-0.4, min(0.4, ex * 0.7)))

        centered = abs(ex) < 0.08 and abs(ey) < 0.08

        if centered:
            if area > 7000:
                print("Cross centered, landing")
                land()
                return True

            sim_call(
                lambda: client.moveByVelocityZBodyFrameAsync(
                    0.0, 0.0, -1.2, 0.4,
                    drivetrain=airsim.DrivetrainType.ForwardOnly,
                    yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=0.0),
                    vehicle_name=VEHICLE_NAME
                ).join(),
                lambda: client.moveByVelocityZBodyFrameAsync(
                    0.0, 0.0, -1.2, 0.4,
                    drivetrain=airsim.DrivetrainType.ForwardOnly,
                    yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=0.0)
                ).join(),
            )
        else:
            sim_call(
                lambda: client.moveByVelocityBodyFrameAsync(vx, vy, 0.0, 0.25, vehicle_name=VEHICLE_NAME).join(),
                lambda: client.moveByVelocityBodyFrameAsync(vx, vy, 0.0, 0.25).join(),
            )

    return False


print("Taking off...")
sim_call(
    lambda: client.takeoffAsync(vehicle_name=VEHICLE_NAME).join(),
    lambda: client.takeoffAsync().join(),
)
move_to_z(Z, 2.5)

start = get_pos()
start_xy = (float(start.x_val), float(start.y_val))
draw_red_cross(start_xy, arm=3.0, box=1.2, z=0.0)
print("Red cross drawn at start")

try:
    print("Phase 1: smooth veer right toward pole area")
    move_on_path([
        (start.x_val + 8.0,  start.y_val + 2.5, Z),
        (start.x_val + 16.0, start.y_val + 6.0, Z),
    ], speed=6.0, timeout=8.0)

    d = get_depth()
    c = center_dist(d)
    if c < 4.0:
        print("Pole-like obstacle detected")

    print("Phase 2: smooth avoid around pole")
    move_on_path([
        (start.x_val + 19.0, start.y_val + 8.0, Z),
        (start.x_val + 22.0, start.y_val + 8.5, Z),
    ], speed=5.5, timeout=6.0)

    print("Phase 3: smooth cut back toward parked car direction")
    move_on_path([
        (start.x_val + 28.0, start.y_val + 6.0, Z),
        (start.x_val + 34.0, start.y_val + 3.0, Z),
    ], speed=6.0, timeout=7.0)

    d = get_depth()
    c = center_dist(d)
    wide = broadness(d)
    if c < 5.0 or wide > 0.15:
        print("Car-like obstacle detected")

    print("Phase 4: fly upward 1m over parked car")
    move_on_path([
        (start.x_val + 38.0, start.y_val + 2.0, Z - 1.0),
        (start.x_val + 42.0, start.y_val + 2.0, Z - 1.0),
    ], speed=5.0, timeout=6.0)

    print("Phase 5: hover")
    time.sleep(1.0)

    print("Phase 6: sharp U-turn")
    sim_call(
        lambda: client.rotateByYawRateAsync(80.0, 1.2, vehicle_name=VEHICLE_NAME).join(),
        lambda: client.rotateByYawRateAsync(80.0, 1.2).join(),
    )

    move_to_z(Z, 2.5)

    print("Phase 7: return through corridor")
    move_on_path([
        (start.x_val + 30.0, start.y_val + 1.0, Z),
        (start.x_val + 18.0, start.y_val + 0.5, Z),
        (start.x_val + 6.0,  start.y_val + 0.0, Z),
        (start.x_val + 1.0,  start.y_val + 0.0, Z),
    ], speed=6.0, timeout=10.0)

    print("Phase 8: camera-based landing on red cross")
    ok = center_and_land_on_cross(timeout=35.0)
    if not ok:
        print("Cross not found well enough, landing near start")
        move_on_path([
            (start.x_val, start.y_val, Z),
        ], speed=2.0, timeout=4.0)
        land()

finally:
    sim_call(
        lambda: client.armDisarm(False, vehicle_name=VEHICLE_NAME),
        lambda: client.armDisarm(False),
    )
    sim_call(
        lambda: client.enableApiControl(False, vehicle_name=VEHICLE_NAME),
        lambda: client.enableApiControl(False),
    )