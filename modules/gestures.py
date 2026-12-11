"""Pinch-and-twist size adjustment; leaves V5 tracking unchanged."""
import math
from collections import deque
from statistics import median


class SizeAdjustment:
    # A 120-degree turn spans the full percentage scale.
    degrees_for_full_scale = 120.0

    def __init__(self):
        self.reset()

    def reset(self):
        self.last_angle = None
        self.total_angle = 0.0
        self.samples = deque(maxlen=3)
        self.filtered_angle = 0.0
        self.start_percent = None

    @staticmethod
    def hand_angle(results, width, height):
        # A palm axis is steadier than the nearly overlapping pinched tips.
        if not results or not results.multi_hand_landmarks:
            return None
        lm = results.multi_hand_landmarks[0].landmark
        dx = (lm[9].x - lm[0].x) * width
        dy = (lm[9].y - lm[0].y) * height
        if math.hypot(dx, dy) < 18:
            return None
        return math.degrees(math.atan2(dy, dx))

    def update(self, angle, percent):
        # Re-anchor after a missing angle instead of jumping.
        if angle is None or self.last_angle is None:
            self.last_angle = angle
            if angle is not None and self.start_percent is None:
                self.start_percent = percent
            return None
        delta = (angle - self.last_angle + 180) % 360 - 180
        self.last_angle = angle
        if abs(delta) > 45:
            return None
        self.total_angle += delta
        self.samples.append(self.total_angle)
        difference = median(self.samples) - self.filtered_angle
        if abs(difference) >= 1.5:
            self.filtered_angle += 0.4 * difference
        return self.start_percent + 100 * self.filtered_angle / self.degrees_for_full_scale
