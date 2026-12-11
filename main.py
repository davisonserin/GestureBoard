import time
import cv2
from modules.hand_tracking import HandTracker
from modules.whiteboard import Whiteboard
from modules.gestures import SizeAdjustment


def main():
    tracker = HandTracker()
    board = Whiteboard()
    adjust = SizeAdjustment()
    cap = cv2.VideoCapture(0)
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        if not cap.isOpened():
            print('Cannot access webcam')
            return
        cv2.namedWindow(board.window_name, cv2.WINDOW_NORMAL)
        clear_start, progress = None, 0
        pinch_action = None
        print('GestureBoard Studio started!')
        print('Pinch: Draw or select color')
        print('Two fingers: Erase | Open palm for 1 second: Clear')
        print('Pinch BRUSH or ERASER at the top and twist to change size')
        print('Press Q to exit')
        while True:
            success, frame = cap.read()
            if not success:
                break
            frame = tracker.detect_hands(cv2.flip(frame, 1))
            data = tracker.get_hand_data(frame)
            h, w = frame.shape[:2]
            visible = bool(tracker.results and tracker.results.multi_hand_landmarks)
            pointer = None
            if data:
                x, y = data['pointer']
                pointer = (int(x * board.width / w), int(y * board.height / h))
            mode = 'POINTER'

            if not visible or not data:
                board.stop_actions()
                # Never turn an interrupted size adjustment into a drawing stroke.
                if pinch_action in ('BRUSH', 'ERASER', 'COLOR'):
                    pinch_action = 'BLOCKED'
                adjust.reset()
            elif tracker.pinch_active:
                # Lock the operation at the start of a pinch, until release.
                if pinch_action is None:
                    pinch_action = board.size_target(pointer)
                    if pinch_action is None:
                        if board.in_palette(pointer):
                            pinch_action = 'COLOR'
                        elif board.in_toolbar(pointer):
                            pinch_action = 'BLOCKED'
                        else:
                            pinch_action = 'DRAW'
                    board.stop_actions()
                    adjust.reset()
                if pinch_action == 'DRAW' and data['pinching'] and not board.in_toolbar(pointer):
                    mode = 'DRAW'
                    board.previous_erase_point = None
                    board.draw(pointer)
                else:
                    board.stop_actions()
                    if pinch_action in ('BRUSH', 'ERASER'):
                        mode = 'ADJUST ' + pinch_action
                        angle = adjust.hand_angle(tracker.results, w, h)
                        percent = adjust.update(angle, board.size_percent(pinch_action))
                        if percent is not None and data['pinching']:
                            board.set_size_percent(pinch_action, percent)
                    elif pinch_action == 'COLOR':
                        mode = 'COLOR SELECT'
                        if data['pinching'] and board.in_palette(pointer):
                            board.select_color(pointer)
            else:
                if pinch_action is not None:
                    board.stop_actions()
                pinch_action = None
                adjust.reset()
                if data['open_palm']:
                    mode = 'CLEAR'
                    board.stop_actions()
                    now = time.monotonic()
                    if clear_start is None:
                        clear_start = now
                    elapsed = min(now - clear_start, 1.0)
                    # Clear only when the hold first reaches one second.
                    if progress < 1.0 <= elapsed:
                        board.clear()
                    progress = elapsed
                elif data['eraser'] and not board.in_toolbar(pointer):
                    mode = 'ERASER'
                    board.previous_draw_point = None
                    board.erase(pointer)
                else:
                    board.stop_actions()

            if mode != 'CLEAR':
                clear_start, progress = None, 0
            board.display(frame, pointer, mode, progress)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()