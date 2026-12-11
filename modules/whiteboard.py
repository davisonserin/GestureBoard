"""GestureBoard Studio: professional UI with V6 size controls and V5 tracking."""
import cv2
import numpy as np


# OpenCV uses BGR rather than RGB.
NAVY = (43, 32, 24)
PANEL = (65, 49, 37)
MUTED = (181, 173, 165)
WHITE = (255, 255, 255)
INK = (52, 39, 30)
ACCENT = (240, 190, 80)
GREEN = (153, 208, 80)
BORDER = (224, 220, 216)
FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA


def text(image, value, point, scale=0.5, color=INK, weight=1):
    cv2.putText(image, value, point, FONT, scale, color, weight, AA)


def rounded(image, box, color, radius=10):
    x1, y1, x2, y2 = box
    radius = min(radius, (x2-x1)//2, (y2-y1)//2)
    cv2.rectangle(image, (x1+radius, y1), (x2-radius, y2), color, -1)
    cv2.rectangle(image, (x1, y1+radius), (x2, y2-radius), color, -1)
    for x in (x1+radius, x2-radius):
        for y in (y1+radius, y2-radius):
            cv2.circle(image, (x, y), radius, color, -1, AA)


class Whiteboard:
    def __init__(self):
        self.width = 1280
        self.height = 720
        self.canvas = np.full((self.height, self.width, 3), 255, dtype=np.uint8)
        self.window_name = 'GestureBoard'
        self.current_color = (0, 0, 0)
        self.brush_size = 6
        self.eraser_size = 35
        self.previous_draw_point = None
        self.previous_erase_point = None
        # Retain original V5 color values, positions and selection hit boxes.
        self.colors = [
            (0, 0, 0), (0, 0, 255), (255, 0, 0), (0, 180, 0),
            (0, 220, 255), (180, 0, 180), (0, 140, 255)
        ]
        self.palette_positions = [(45 + i * 55, 45) for i in range(len(self.colors))]
        self.color_names = ['Black', 'Red', 'Blue', 'Green', 'Yellow', 'Purple', 'Orange']
        self.header_height = 96
        self.footer_y = 680
        self.camera_box = (1020, 110, 1264, 308)
        self.size_controls = {'BRUSH': (754, 14, 865, 81),
                              'ERASER': (875, 14, 990, 81)}
        self.size_limits = {'BRUSH': (2, 40), 'ERASER': (10, 100)}
        self.chrome = self._make_chrome()
        print('GestureBoard Studio: size controls ready')

    def size_target(self, point):
        if point is not None:
            x, y = point
            for tool, (x1, y1, x2, y2) in self.size_controls.items():
                if x1 <= x <= x2 and y1 <= y <= y2:
                    return tool
        return None

    def in_toolbar(self, point):
        return point is not None and not self._in_drawing_area(point)

    def size_percent(self, tool):
        size = self.brush_size if tool == 'BRUSH' else self.eraser_size
        return 100.0 * size / self.size_limits[tool][1]

    def set_size_percent(self, tool, percent):
        minimum, maximum = self.size_limits[tool]
        size = max(minimum, min(maximum, round(percent * maximum / 100)))
        if tool == 'BRUSH':
            self.brush_size = size
        else:
            self.eraser_size = size

    def in_palette(self, point):
        if point is None:
            return False
        x, y = point
        return 0 <= y < 85 and 10 < x < 450

    def select_color(self, point):
        if point is None:
            return False
        for color, (x, y) in zip(self.colors, self.palette_positions):
            if (point[0]-x)**2 + (point[1]-y)**2 < 25**2:
                self.current_color = color
                return True
        return False

    def _in_drawing_area(self, point):
        if point is None:
            return False
        x, y = point
        x1, y1, x2, y2 = self.camera_box
        return (0 <= x < self.width and self.header_height <= y < self.footer_y
                and not (x1 <= x <= x2 and y1 <= y <= y2))

    def _stroke(self, point, previous, color, size, radius):
        if not self._in_drawing_area(point):
            return None
        if previous is not None:
            cv2.line(self.canvas, previous, point, color, size, AA)
        cv2.circle(self.canvas, point, radius, color, -1, AA)
        return point

    def draw(self, point):
        self.previous_draw_point = self._stroke(
            point, self.previous_draw_point, self.current_color,
            self.brush_size, max(1, self.brush_size // 2))

    def erase(self, point):
        self.previous_erase_point = self._stroke(
            point, self.previous_erase_point, WHITE,
            self.eraser_size, self.eraser_size // 2)

    def stop_actions(self):
        self.previous_draw_point = None
        self.previous_erase_point = None

    def clear(self):
        self.canvas[:] = 255
        self.stop_actions()

    def _make_chrome(self):
        """Cache the static interface instead of redrawing it every frame."""
        image = np.full_like(self.canvas, 255)
        image[:self.header_height] = NAVY
        cv2.line(image, (0, 95), (1279, 95), ACCENT, 2, AA)
        text(image, 'COLOR PALETTE', (22, 19), 0.43, MUTED)
        text(image, 'Pinch a color to select', (22, 81), 0.41, MUTED)
        cv2.line(image, (438, 14), (438, 81), PANEL, 1, AA)
        # Application mark and wordmark.
        rounded(image, (458, 23, 493, 58), ACCENT, 9)
        cv2.line(image, (468, 48), (482, 33), NAVY, 4, AA)
        cv2.circle(image, (468, 48), 2, NAVY, -1, AA)
        text(image, 'GestureBoard', (503, 45), 0.82, WHITE, 2)
        text(image, 'STUDIO  /  SIZE CONTROL', (504, 65), 0.40, MUTED)
        # Size control buttons; hit boxes match the rendered cards.
        for label, box in self.size_controls.items():
            rounded(image, box, PANEL, 9)
            text(image, label, (box[0]+11, 33), 0.43, MUTED)
        rounded(image, (1001, 14, 1258, 81), PANEL, 9)
        text(image, 'ACTIVE MODE', (1016, 33), 0.43, MUTED)
        # Webcam panel stays in the corner, leaving the rest of the board white.
        rounded(image, (1020, 110, 1264, 308), BORDER, 11)
        rounded(image, (1021, 111, 1263, 307), (248, 247, 245), 10)
        text(image, 'CAMERA PREVIEW', (1033, 133), 0.42, INK, 1)
        # Slim gesture reference at the bottom.
        image[self.footer_y:] = (245, 243, 241)
        cv2.line(image, (0, self.footer_y), (1279, self.footer_y), BORDER, 1, AA)
        hints = [(22, 'INDEX', 'Pointer'), (235, 'PINCH', 'Draw / color'),
                 (495, 'TWO FINGERS', 'Erase'), (770, 'PALM 1s', 'Clear')]
        for x, key, action in hints:
            text(image, key, (x, 704), 0.43, INK, 1)
            width = cv2.getTextSize(key, FONT, 0.43, 1)[0][0]
            text(image, action, (x+width+13, 704), 0.46, (112, 101, 91))
        rounded(image, (1162, 689, 1190, 713), WHITE, 5)
        text(image, 'Q', (1170, 707), 0.48, INK, 1)
        text(image, 'Exit', (1200, 705), 0.48, INK)
        return image

    def render(self, camera_frame, pointer=None, mode='POINTER', clear_progress=0):
        """Return the complete screen. UI is never written into drawing data."""
        image = self.canvas.copy()
        image[:self.header_height] = self.chrome[:self.header_height]
        image[self.footer_y:] = self.chrome[self.footer_y:]
        x1, y1, x2, y2 = self.camera_box
        image[y1:y2+1, x1:x2+1] = self.chrome[y1:y2+1, x1:x2+1]
        for color, position in zip(self.colors, self.palette_positions):
            cv2.circle(image, position, 19, (128, 119, 109), -1, AA)
            cv2.circle(image, position, 17, color, -1, AA)
            if color == self.current_color:
                cv2.circle(image, position, 23, ACCENT, 2, AA)
        hovered_tool = self.size_target(pointer)
        for tool, (x1, y1, x2, y2) in self.size_controls.items():
            active_size = mode == 'ADJUST ' + tool
            hovered = hovered_tool == tool
            accent = GREEN if active_size else ACCENT
            if active_size or hovered:
                cv2.rectangle(image, (x1, y1), (x2, y2), accent, 1, AA)
            size = self.brush_size if tool == 'BRUSH' else self.eraser_size
            percent = self.size_percent(tool)
            text(image, f'{percent:.0f}% / {size}px', (x1+10, 57), 0.45, WHITE, 1)
            left, right = x1+10, x2-10
            rounded(image, (left, 66, right, 72), NAVY, 3)
            length = round((right-left)*percent/100)
            if length:
                cv2.rectangle(image, (left, 66), (left+length, 72), accent, -1)
        active = 'NO HAND' if pointer is None and mode == 'POINTER' else mode
        mode_color = {'DRAW': GREEN, 'ERASER': (120, 205, 250),
                      'CLEAR': (130, 170, 255), 'COLOR SELECT': ACCENT,
                      'ADJUST BRUSH': GREEN, 'ADJUST ERASER': GREEN,
                      'POINTER': ACCENT}.get(active, MUTED)
        if active == 'CLEAR' and clear_progress >= 1:
            active = 'CLEARED'
            mode_color = GREEN
        cv2.circle(image, (1020, 55), 5, mode_color, -1, AA)
        text(image, active, (1033, 61), 0.65, mode_color, 2)
        if mode.startswith('ADJUST '):
            text(image, 'Twist left / right - release to finish', (1016, 75), 0.36, WHITE)
        if clear_progress > 0:
            progress = max(0, min(1, clear_progress))
            rounded(image, (1016, 69, 1244, 75), NAVY, 3)
            length = round(228*progress)
            if length > 0:
                cv2.rectangle(image, (1016, 69), (1016+length, 75), mode_color, -1)
        # Preserve the original webcam's aspect ratio when it is 640x480.
        if camera_frame is not None and camera_frame.size:
            preview = cv2.resize(camera_frame, (216, 162), interpolation=cv2.INTER_AREA)
            image[140:302, 1034:1250] = preview
        else:
            image[140:302, 1034:1250] = NAVY
            text(image, 'Camera unavailable', (1046, 225), 0.48, MUTED)
        # Draw pointer last: it remains visible over swatches and chrome.
        if pointer is not None:
            p = (int(pointer[0]), int(pointer[1]))
            if mode == 'ERASER':
                r = max(2, self.eraser_size//2)
                cv2.circle(image, p, r, WHITE, 3, AA)
                cv2.circle(image, p, r, (100, 100, 100), 1, AA)
            elif mode == 'DRAW' and self._in_drawing_area(p):
                r = max(2, self.brush_size//2)
                cv2.circle(image, p, r+3, WHITE, 1, AA)
                cv2.circle(image, p, r, self.current_color, -1, AA)
            else:
                cv2.circle(image, p, 11, WHITE, 3, AA)
                cv2.circle(image, p, 10, (168, 115, 30), 2, AA)
                cv2.circle(image, p, 2, (168, 115, 30), -1, AA)
        return image

    def display(self, camera_frame, pointer=None, mode='POINTER', clear_progress=0):
        cv2.imshow(self.window_name, self.render(camera_frame, pointer, mode, clear_progress))
