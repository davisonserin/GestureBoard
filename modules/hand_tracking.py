import math
import time
from collections import deque
from statistics import median

import cv2
import mediapipe as mp


class HandTracker:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        # Try 0 if the terminal reports a low FPS. 1 is the more accurate model.
        self.hands = self.mp_hands.Hands(
            static_image_mode=False, max_num_hands=1, model_complexity=1,
            min_detection_confidence=0.55, min_tracking_confidence=0.50
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.results = None
        self.show_landmarks = True
        self.control_margin = 0.05
        self.dead_zone = 1.2  # camera pixels
        self.slow_tau = 0.12  # seconds; larger means steadier but slower
        self.fast_tau = 0.045
        self.pinch_start = 0.33
        self.pinch_release = 0.48
        self.grace_seconds = 0.25
        self.last_shape = None
        self.stats_start = time.monotonic()
        self.stats_frames = self.stats_tracked = 0
        self.reset_tracking()
        print('GestureBoard V5 tracking loaded (FPS diagnostics every 5 seconds)')

    def detect_hands(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        self.results = self.hands.process(rgb)
        hands = self.results.multi_hand_landmarks
        self.stats_frames += 1
        self.stats_tracked += bool(hands)
        now = time.monotonic()
        elapsed = now - self.stats_start
        if elapsed >= 5:
            print(f'[Tracking] {self.stats_frames / elapsed:.1f} FPS | '
                  f'Hand visible: {100*self.stats_tracked/self.stats_frames:.0f}%', flush=True)
            self.stats_start = now
            self.stats_frames = self.stats_tracked = 0
        if hands and self.show_landmarks:
            self.mp_draw.draw_landmarks(frame, hands[0], self.mp_hands.HAND_CONNECTIONS)
        return frame

    def reset_tracking(self):
        self.samples = deque(maxlen=3)
        self.filtered_point = None
        self.last_time = None
        self.last_seen = None
        self.pinch_active = False
        self.finger_states = {}
        self.active_gesture = self.candidate_gesture = 'POINTER'
        self.gesture_frames = 0

    def smooth_position(self, point, now):
        self.samples.append(tuple(point))
        target = tuple(median(p[i] for p in self.samples) for i in range(2))
        if self.filtered_point is None:
            self.filtered_point = target
            self.last_time = now
            return target
        dt = max(1/240, min(now - self.last_time, 0.10))
        self.last_time = now
        distance = math.dist(target, self.filtered_point)
        if distance <= self.dead_zone:
            return self.filtered_point
        # Bounded, distance-based gain: noise spikes cannot drive gain arbitrarily high.
        blend = min(1.0, max(0.0, (distance - 4.0) / 36.0))
        tau = self.slow_tau + blend * (self.fast_tau - self.slow_tau)
        alpha = 1 - math.exp(-dt / tau)
        self.filtered_point = tuple(a + alpha*(b-a) for a,b in zip(self.filtered_point,target))
        return self.filtered_point

    @staticmethod
    def angle(a, b, c):
        u = tuple(x-y for x,y in zip(a,b))
        v = tuple(x-y for x,y in zip(c,b))
        length = math.sqrt(sum(x*x for x in u)*sum(x*x for x in v))
        if length < 1e-12:
            return 0.0
        cosine = sum(x*y for x,y in zip(u,v))/length
        return math.degrees(math.acos(max(-1.0,min(1.0,cosine))))

    def finger_is_up(self, points, mcp, pip, dip, tip):
        # One primary joint plus fingertip reach: less restrictive than V4.
        angle = self.angle(points[mcp], points[pip], points[dip])
        palm = tuple((points[0][i]+points[9][i])/2 for i in range(3))
        old = self.finger_states.get(tip, False)
        up = (angle >= (130 if old else 150) and
              math.dist(palm,points[tip]) > math.dist(palm,points[pip])*(1.01 if old else 1.07))
        self.finger_states[tip] = up
        return up

    def stabilize_gesture(self, raw):
        if raw == self.active_gesture:
            self.candidate_gesture = raw
            self.gesture_frames = 0
            return raw
        if raw != self.candidate_gesture:
            self.candidate_gesture = raw
            self.gesture_frames = 1
        else:
            self.gesture_frames += 1
        # Clear immediately stops when its pose is lost; no stale clear timer.
        # Drawing/erasing also stop immediately, so releasing cannot add strokes.
        required = 3 if raw == 'CLEAR' else 2
        self.active_gesture = raw if self.gesture_frames >= required else 'POINTER'
        return self.active_gesture

    def map_pointer(self, point, w, h):
        m = self.control_margin
        x = max(0.0,min(1.0,(point[0]/w-m)/(1-2*m)))
        y = max(0.0,min(1.0,(point[1]/h-m)/(1-2*m)))
        return x*(w-1), y*(h-1)

    def output(self, point, gesture, w, h):
        return {'pointer': self.map_pointer(point,w,h),
                'pinching': gesture == 'DRAW', 'eraser': gesture == 'ERASER',
                'open_palm': gesture == 'CLEAR'}

    def get_hand_data(self, frame):
        now = time.monotonic()
        h,w = frame.shape[:2]
        if self.last_shape != (h,w):
            self.reset_tracking()
            self.last_shape = (h,w)
        if not self.results or not self.results.multi_hand_landmarks:
            # Keep the cursor visible for a brief dropout, but stop ALL actions.
            self.active_gesture = self.candidate_gesture = 'POINTER'
            self.gesture_frames = 0
            self.pinch_active = False
            self.finger_states.clear()
            if self.last_seen is not None and now-self.last_seen <= self.grace_seconds:
                return self.output(self.filtered_point,'POINTER',w,h)
            self.reset_tracking()
            return None
        if self.last_seen is not None and now-self.last_seen > self.grace_seconds:
            self.reset_tracking()
        self.last_seen = now
        hand = self.results.multi_hand_landmarks[0]
        image_points = [(lm.x*w,lm.y*h) for lm in hand.landmark]
        world = getattr(self.results,'multi_hand_world_landmarks',None)
        points = ([(lm.x,lm.y,lm.z) for lm in world[0].landmark] if world else
                  [(lm.x*w,lm.y*h,lm.z*w) for lm in hand.landmark])
        index, middle, ring, pinky = (
            self.finger_is_up(points, i, i+1, i+2, i+3) for i in range(5, 18, 4)
        )
        size = max(math.dist(image_points[5],image_points[17]),
                   0.75*math.dist(image_points[0],image_points[9]),1.0)
        pinch = math.dist(image_points[4],image_points[8])/size
        self.pinch_active = pinch < (self.pinch_release if self.pinch_active else self.pinch_start)
        if self.pinch_active:
            raw = 'DRAW'
        elif index and middle and ring and pinky and pinch > 0.55:
            raw = 'CLEAR'
        elif index and middle and not ring and not pinky:
            raw = 'ERASER'
        else:
            raw = 'POINTER'
        gesture = self.stabilize_gesture(raw)
        point = self.smooth_position(image_points[8],now)
        return self.output(point,gesture,w,h)

    def close(self):
        self.hands.close()
