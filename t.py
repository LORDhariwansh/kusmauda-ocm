import cv2
import numpy as np
import os
import time
import winsound
from datetime import datetime

VIDEO_PATH = "Thermal_Camera_Coal_Temperatur.mp4"

ZONE_NAME = "Coal Stockyard - Zone 1"

ROI = (100, 250, 1150, 650)

RED_BLUE_THRESHOLD = 20
RED_GREEN_THRESHOLD = 8

MIN_HOT_AREA = 2
PERSISTENCE_FRAMES = 3

STAGE2_GROWTH = 1.3
STAGE3_GROWTH = 2.5
STAGE4_GROWTH = 4.0

STAGE2_INTENSITY = 15
STAGE3_INTENSITY = 35
STAGE4_INTENSITY = 50

ALERT_COOLDOWN = 5

os.makedirs("alerts", exist_ok=True)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("ERROR: Could not open video")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 24

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

previous_area = 0
previous_score = 0

baseline_area = 0
baseline_score = 0

hotspot_counter = 0
stage = 1

last_alert_time = 0
event_number = 0
frame_number = 0

while True:

    ret, frame = cap.read()

    if not ret:

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        previous_area = 0
        previous_score = 0
        baseline_area = 0
        baseline_score = 0
        hotspot_counter = 0
        stage = 1
        frame_number = 0

        continue

    frame_number += 1

    x1, y1, x2, y2 = ROI
    roi = frame[y1:y2, x1:x2]

    B, G, R = cv2.split(roi)

    R = R.astype(np.int16)
    G = G.astype(np.int16)
    B = B.astype(np.int16)

    red_blue = R - B
    red_green = R - G

    hot_mask = (
        (red_blue > RED_BLUE_THRESHOLD) &
        (red_green > RED_GREEN_THRESHOLD)
    )

    hot_mask = hot_mask.astype(np.uint8) * 255

    kernel = np.ones((3, 3), np.uint8)

    hot_mask = cv2.morphologyEx(
        hot_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    hot_mask = cv2.morphologyEx(
        hot_mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        hot_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    total_hot_area = 0
    largest_area = 0
    largest_contour = None
    hottest_score = 0

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < MIN_HOT_AREA:
            continue

        total_hot_area += area

        if area > largest_area:

            largest_area = area
            largest_contour = contour

            mask = np.zeros(
                hot_mask.shape,
                dtype=np.uint8
            )

            cv2.drawContours(
                mask,
                [contour],
                -1,
                255,
                -1
            )

            values = red_blue[mask == 255]

            if len(values) > 0:
                hottest_score = float(np.max(values))

    if largest_area >= MIN_HOT_AREA:

        hotspot_counter += 1

        if baseline_area == 0:
            baseline_area = largest_area
            baseline_score = hottest_score

    else:

        hotspot_counter = 0

    if baseline_area > 0:

        growth_from_baseline = (
            largest_area / baseline_area
        )

        thermal_from_baseline = (
            hottest_score - baseline_score
        )

    else:

        growth_from_baseline = 1
        thermal_from_baseline = 0

    if previous_area > 0:

        frame_growth = (
            largest_area / previous_area
        )

    else:

        frame_growth = 1

    frame_thermal_change = (
        hottest_score - previous_score
    )

    stage = 1

    if hotspot_counter >= PERSISTENCE_FRAMES:

        if (
            growth_from_baseline >= STAGE4_GROWTH
            or
            thermal_from_baseline >= STAGE4_INTENSITY
        ):

            stage = 4

        elif (
            growth_from_baseline >= STAGE3_GROWTH
            or
            thermal_from_baseline >= STAGE3_INTENSITY
        ):

            stage = 3

        elif (
            growth_from_baseline >= STAGE2_GROWTH
            or
            thermal_from_baseline >= STAGE2_INTENSITY
        ):

            stage = 2

        else:

            stage = 1

    if stage == 1:

        status = "NORMAL"
        status_color = (0, 255, 0)

    elif stage == 2:

        status = "WARNING"
        status_color = (0, 165, 255)

    elif stage == 3:

        status = "CRITICAL ALERT"
        status_color = (0, 0, 255)

    else:

        status = "EMERGENCY"
        status_color = (0, 0, 255)

    if largest_contour is not None:

        x, y, w, h = cv2.boundingRect(
            largest_contour
        )

        x += x1
        y += y1

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            status_color,
            3
        )

        cv2.circle(
            frame,
            (x + w // 2, y + h // 2),
            6,
            status_color,
            -1
        )

        cv2.putText(
            frame,
            "HOTSPOT",
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            status_color,
            2
        )

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    if stage >= 3:

        current_time = time.time()

        if current_time - last_alert_time >= ALERT_COOLDOWN:

            event_number += 1

            filename = (
                f"alerts/event_{event_number}_"
                f"stage_{stage}.jpg"
            )

            cv2.imwrite(
                filename,
                frame
            )

            try:

                if stage == 4:

                    winsound.Beep(1800, 600)
                    winsound.Beep(2000, 600)
                    winsound.Beep(2200, 600)

                else:

                    winsound.Beep(1500, 700)

            except:

                print("THERMAL ALERT!")

            print()
            print("================================")
            print("THERMAL ALERT")
            print("Zone:", ZONE_NAME)
            print("Time:", timestamp)
            print("Stage:", stage)
            print("Status:", status)
            print("Hot Area:", int(largest_area))
            print("Growth:", round(
                growth_from_baseline, 2
            ))
            print("Thermal Change:", round(
                thermal_from_baseline, 2
            ))
            print("================================")

            last_alert_time = current_time

    cv2.rectangle(
        frame,
        (15, 15),
        (520, 235),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        "AI THERMAL MONITORING",
        (30, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"ZONE: {ZONE_NAME}",
        (30, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    cv2.putText(
        frame,
        f"STAGE: {stage}",
        (30, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        status_color,
        2
    )

    cv2.putText(
        frame,
        f"STATUS: {status}",
        (30, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        status_color,
        2
    )

    cv2.putText(
        frame,
        f"Hot Area: {int(largest_area)} px",
        (30, 165),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1
    )

    cv2.putText(
        frame,
        f"Growth: {growth_from_baseline:.2f}x",
        (30, 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1
    )

    cv2.putText(
        frame,
        timestamp,
        (30, 215),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1
    )

    if stage == 4:

        cv2.rectangle(
            frame,
            (5, 5),
            (width - 5, height - 5),
            (0, 0, 255),
            10
        )

        cv2.putText(
            frame,
            "!!! EMERGENCY !!!",
            (width // 2 - 180, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 0, 255),
            3
        )

    elif stage == 3:

        cv2.rectangle(
            frame,
            (5, 5),
            (width - 5, height - 5),
            (0, 0, 255),
            5
        )

        cv2.putText(
            frame,
            "THERMAL ALERT",
            (width // 2 - 150, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            3
        )

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (255, 255, 255),
        1
    )

    cv2.imshow(
        "Uchit Technology - AI Early Fire Detection",
        frame
    )

    key = cv2.waitKey(
        max(1, int(1000 / fps))
    ) & 0xFF

    if key == ord("q"):
        break

    elif key == ord("r"):

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            0
        )

        previous_area = 0
        previous_score = 0
        baseline_area = 0
        baseline_score = 0
        hotspot_counter = 0
        stage = 1
        frame_number = 0

    previous_area = largest_area
    previous_score = hottest_score

cap.release()
cv2.destroyAllWindows()