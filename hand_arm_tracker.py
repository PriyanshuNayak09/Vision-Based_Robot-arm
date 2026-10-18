import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import math

# ── CONFIG ─────────────────────────────
CAMERA_INDEX = 0
RESOLUTION = (640, 480)

SMOOTH = 0.6        # primary smoothing
BETA = 0.5          # second-stage filter
DAMPING = 0.7       # inertia damping
TRAIL = 10          # trail length

# ── MEDIAPIPE ─────────────────────────
mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands

pose = mp_pose.Pose(
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

hands = mp_hands.Hands(max_num_hands=1)

# ── FILTER FUNCTIONS ───────────────────
def smooth(prev, curr, alpha):
    return alpha * curr + (1 - alpha) * prev

def apply_filters(curr, prev, raw):
    # stage 1
    curr[:] = smooth(curr, raw, SMOOTH)

    # stage 2
    curr[:] = BETA * curr + (1 - BETA) * raw

    # damping
    curr[:] = DAMPING * prev + (1 - DAMPING) * curr

    prev[:] = curr
    return curr

# ── GRIP DETECTION ────────────────────
def detect_grip(hand_landmarks, w, h):
    tips = [8, 12, 16, 20]
    wrist = hand_landmarks.landmark[0]

    wrist_pt = np.array([wrist.x * w, wrist.y * h])

    d = []
    for t in tips:
        tip = hand_landmarks.landmark[t]
        tip_pt = np.array([tip.x * w, tip.y * h])
        d.append(np.linalg.norm(tip_pt - wrist_pt))

    return np.mean(d) > 80

# ── MAIN ──────────────────────────────
def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(3, RESOLUTION[0])
    cap.set(4, RESOLUTION[1])

    plt.ion()
    fig = plt.figure(figsize=(12,5))

    ax_cam = fig.add_subplot(1,2,1)
    ax_arm = fig.add_subplot(1,2,2)

    ax_cam.set_title("Camera Feed")
    ax_cam.axis("off")

    ax_arm.set_title("4DOF Arm")
    ax_arm.set_xlim(0, RESOLUTION[0])
    ax_arm.set_ylim(RESOLUTION[1], 0)
    ax_arm.set_aspect("equal")
    ax_arm.axis("off")

    im = ax_cam.imshow(np.zeros((480,640,3),dtype=np.uint8))

    # Arm visuals
    upper_line, = ax_arm.plot([], [], 'b-', lw=4)
    lower_line, = ax_arm.plot([], [], 'g-', lw=3)
    joints, = ax_arm.plot([], [], 'ko', ms=6)
    gripper, = ax_arm.plot([], [], 'r-', lw=3)

    # Labels
    txt_shoulder = ax_arm.text(0,0,"", color='black')
    txt_elbow = ax_arm.text(0,0,"", color='black')
    txt_wrist = ax_arm.text(0,0,"", color='black')
    txt_grip = ax_arm.text(0,0,"", color='black')

    # States
    shoulder_s = np.array([0.,0.])
    elbow_s = np.array([0.,0.])
    wrist_s = np.array([0.,0.])

    prev_sh = np.array([0.,0.])
    prev_el = np.array([0.,0.])
    prev_wr = np.array([0.,0.])

    # Trails
    shoulder_trail = deque(maxlen=TRAIL)
    elbow_trail = deque(maxlen=TRAIL)
    wrist_trail = deque(maxlen=TRAIL)
    trail_plots = []

    while plt.fignum_exists(fig.number):
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame,1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        pose_res = pose.process(rgb)
        hand_res = hands.process(rgb)

        h, w = frame.shape[:2]

        # Clear trails
        for p in trail_plots:
            p.remove()
        trail_plots.clear()

        grip_open = False

        if hand_res.multi_hand_landmarks:
            grip_open = detect_grip(hand_res.multi_hand_landmarks[0], w, h)

        if pose_res.pose_landmarks:
            lm = pose_res.pose_landmarks.landmark

            shoulder = np.array([
                lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].x * w,
                lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].y * h
            ])

            elbow = np.array([
                lm[mp_pose.PoseLandmark.RIGHT_ELBOW].x * w,
                lm[mp_pose.PoseLandmark.RIGHT_ELBOW].y * h
            ])

            wrist = np.array([
                lm[mp_pose.PoseLandmark.RIGHT_WRIST].x * w,
                lm[mp_pose.PoseLandmark.RIGHT_WRIST].y * h
            ])

            # Apply filters
            shoulder_s = apply_filters(shoulder_s, prev_sh, shoulder)
            elbow_s = apply_filters(elbow_s, prev_el, elbow)
            wrist_s = apply_filters(wrist_s, prev_wr, wrist)

            # Store trails
            shoulder_trail.append(shoulder_s.copy())
            elbow_trail.append(elbow_s.copy())
            wrist_trail.append(wrist_s.copy())

            # Angles
            base_ang = math.degrees(math.atan2(
                elbow_s[1]-shoulder_s[1],
                elbow_s[0]-shoulder_s[0]
            ))

            el_ang = math.degrees(math.acos(
                np.dot(shoulder_s-elbow_s, wrist_s-elbow_s) /
                (np.linalg.norm(shoulder_s-elbow_s)*np.linalg.norm(wrist_s-elbow_s)+1e-6)
            ))

            wr_ang = math.degrees(math.atan2(
                wrist_s[1]-elbow_s[1],
                wrist_s[0]-elbow_s[0]
            ))

            # Draw arm
            upper_line.set_data(
                [shoulder_s[0], elbow_s[0]],
                [shoulder_s[1], elbow_s[1]]
            )

            lower_line.set_data(
                [elbow_s[0], wrist_s[0]],
                [elbow_s[1], wrist_s[1]]
            )

            joints.set_data(
                [shoulder_s[0], elbow_s[0], wrist_s[0]],
                [shoulder_s[1], elbow_s[1], wrist_s[1]]
            )

            # Trails
            for i in range(len(wrist_trail)):
                alpha = i / len(wrist_trail)

                p1, = ax_arm.plot(*wrist_trail[i], 'ro', alpha=alpha*0.6, ms=4)
                p2, = ax_arm.plot(*elbow_trail[i], 'go', alpha=alpha*0.6, ms=4)
                p3, = ax_arm.plot(*shoulder_trail[i], 'bo', alpha=alpha*0.6, ms=4)

                trail_plots.extend([p1, p2, p3])

            # Labels
            txt_shoulder.set_position((shoulder_s[0], shoulder_s[1]-25))
            txt_shoulder.set_text(f"Shoulder: {base_ang:.1f}°")

            txt_elbow.set_position((elbow_s[0], elbow_s[1]-25))
            txt_elbow.set_text(f"Elbow: {el_ang:.1f}°")

            txt_wrist.set_position((wrist_s[0], wrist_s[1]-25))
            txt_wrist.set_text(f"Wrist: {wr_ang:.1f}°")

            # Gripper
            direction = wrist_s - elbow_s
            direction = direction / (np.linalg.norm(direction)+1e-6)
            perp = np.array([-direction[1], direction[0]])

            if grip_open:
                p1 = wrist_s + perp * 30
                p2 = wrist_s - perp * 30
                txt_grip.set_text("OPEN")
            else:
                p1 = wrist_s
                p2 = wrist_s + direction * 10
                txt_grip.set_text("CLOSED")

            gripper.set_data([p1[0], p2[0]], [p1[1], p2[1]])
            txt_grip.set_position((wrist_s[0], wrist_s[1]-50))

        im.set_data(rgb)
        fig.canvas.draw_idle()
        fig.canvas.flush_events()

    cap.release()

if __name__ == "__main__":
    main()