#!/usr/bin/env python
# coding: utf-8

import sys, time, queue, threading, random
import cv2
import numpy as np
import mediapipe as mp
from PyQt6.QtWidgets import QApplication, QLabel, QWidget, QVBoxLayout
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import Qt, QThread, pyqtSignal, pyqtSlot

SCREEN_W, SCREEN_H = 1280, 720

PADDLE_W, PADDLE_H = 200, 20
PADDLE_Y = SCREEN_H - 100
PADDLE_SMOOTH_ALPHA = 0.25  # EMA smoothing for paddle x


BALL_RADIUS = 12
BALL_SPEED_INIT = 500.0
BALL_SPEED_X_INIT = 400.0
BALL_SPEED_INC_FACTOR = 1.05
BALL_RESPAWN_Y = 220

class CaptureThread(QThread):
    frame_ready = pyqtSignal(np.ndarray)

    def __init__(self, frame_queue, max_queue=2, cam_index=0): # Keep queue tiny to minimize latency
        super().__init__()
        self.queue = frame_queue
        self.max_queue = max_queue
        self.running = True
        self.cap = cv2.VideoCapture(cam_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, SCREEN_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SCREEN_H)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

    def run(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Keep queue tiny to reduce latency
            if self.queue.qsize() >= self.max_queue:
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    pass
            self.queue.put(frame_rgb)
            self.frame_ready.emit(frame_rgb)

    def stop(self):
        self.running = False
        self.quit()
        self.wait()
        self.cap.release()

class InferenceThread(QThread):
    # Emit BGR frame, avg_fps, avg_latency_ms, score
    result_ready = pyqtSignal(np.ndarray, float, float, int)

    def __init__(self, frame_queue):
        super().__init__()
        self.queue = frame_queue
        self.running = True

        # Game state
        self.w, self.h = SCREEN_W, SCREEN_H
        self.paddle_x = (self.w - PADDLE_W) // 2
        self.ball_x = self.w // 2
        self.ball_y = BALL_RESPAWN_Y
        # velocity in px/sec
        self.vx = random.choice([-BALL_SPEED_X_INIT, BALL_SPEED_X_INIT])
        self.vy = BALL_SPEED_INIT
        self.score = 0

        # Performance stats
        self.frame_count = 0
        self.total_latency = 0.0
        self.start_time = time.perf_counter()
        self.prev_time = self.start_time

        # Mediapipe Hands (classic API - stable)
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )

    def _respawn_ball(self):
        self.ball_x = random.randint(120, self.w - 120)
        self.ball_y = BALL_RESPAWN_Y
        self.vx = random.choice([-BALL_SPEED_X_INIT, BALL_SPEED_X_INIT])
        self.vy = BALL_SPEED_INIT

    def run(self):
        while self.running:
            try:
                frame_rgb = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue

            # Measure latency for hand detection
            t0 = time.perf_counter()
            result = self.hands.process(frame_rgb)   # RGB expected
            latency_ms = (time.perf_counter() - t0) * 1000.0

            # BGR for drawing
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            # h, w, _ = frame_bgr.shape  # Uncomment to check camera's frame size
            # print(f"Actual frame size from camera: {w}x{h}")  # Uncomment to check camera's frame size

            # Time step for frame-rate–independent physics
            now = time.perf_counter()
            dt = now - self.prev_time
            self.prev_time = now
            # clamp dt to avoid huge jumps if paused
            dt = min(dt, 1/20.0)

            # --- Hand → paddle control
            if result and result.multi_hand_landmarks:
                hand = result.multi_hand_landmarks[0]
                # draw landmarks for feedback
                mp_draw = mp.solutions.drawing_utils
                mp_draw.draw_landmarks(frame_bgr, hand, self.mp_hands.HAND_CONNECTIONS)

                h, w, _ = frame_bgr.shape
                tip = hand.landmark[8]
                finger_x = int(tip.x * w) - PADDLE_W // 2
                # EMA smoothing
                target = np.clip(finger_x, 0, self.w - PADDLE_W)
                self.paddle_x = int((1 - PADDLE_SMOOTH_ALPHA) * self.paddle_x + PADDLE_SMOOTH_ALPHA * target)

            # --- Ball physics (dt-based)
            self.ball_x += int(self.vx * dt)
            self.ball_y += int(self.vy * dt)

            # Wall bounces (left/right)
            if self.ball_x <= BALL_RADIUS:
                self.ball_x = BALL_RADIUS
                self.vx = abs(self.vx)
            elif self.ball_x >= self.w - BALL_RADIUS:
                self.ball_x = self.w - BALL_RADIUS
                self.vx = -abs(self.vx)

            # Top bounce
            if self.ball_y <= BALL_RADIUS:
                self.ball_y = BALL_RADIUS
                self.vy = abs(self.vy)

            # Paddle collision (AABB + radius)
            if (PADDLE_Y - BALL_RADIUS <= self.ball_y <= PADDLE_Y + PADDLE_H) and \
               (self.paddle_x - BALL_RADIUS <= self.ball_x <= self.paddle_x + PADDLE_W + BALL_RADIUS):
                # reflect upward and speed up slightly
                self.ball_y = PADDLE_Y - BALL_RADIUS
                self.vy = -abs(self.vy) * BALL_SPEED_INC_FACTOR
                self.vx = self.vx * BALL_SPEED_INC_FACTOR
                # add a little English based on hit position
                hit_center = (self.ball_x - (self.paddle_x + PADDLE_W/2)) / (PADDLE_W/2)
                self.vx += hit_center * 120.0  # tweak side spin

            # Bottom = miss → score+1 and respawn
            if self.ball_y >= self.h - BALL_RADIUS:
                self.score += 1
                self._respawn_ball()

            # --- Draw
            # paddle
            cv2.rectangle(
                frame_bgr,
                (self.paddle_x, PADDLE_Y),
                (self.paddle_x + PADDLE_W, PADDLE_Y + PADDLE_H),
                (255, 0, 0), -1
            )
            # ball
            cv2.circle(frame_bgr, (int(self.ball_x), int(self.ball_y)), BALL_RADIUS, (0, 255, 255), -1)
            # score
            cv2.putText(frame_bgr, f"Score: {self.score}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

            # FPS & latency (averages)
            self.frame_count += 1
            self.total_latency += latency_ms
            elapsed = now - self.start_time
            fps = self.frame_count / elapsed if elapsed > 0 else 0.0
            avg_latency = self.total_latency / self.frame_count if self.frame_count > 0 else 0.0

            cv2.putText(frame_bgr, f"FPS: {fps:.1f}", (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.putText(frame_bgr, f"Latency: {avg_latency:.1f} ms", (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            # Emit to GUI
            self.result_ready.emit(frame_bgr, fps, avg_latency, self.score)

    def stop(self):
        self.running = False
        self.quit()
        self.wait()
        try:
            self.hands.close()
        except Exception:
            pass

class HandBounceApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Hand Bounce Game")
        self.setGeometry(100, 100, SCREEN_W, SCREEN_H)

        self.label = QLabel(self)
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setScaledContents(True)

        layout = QVBoxLayout()
        layout.addWidget(self.label)
        self.setLayout(layout)

        self.frame_queue = queue.Queue(maxsize=2)
        self.capture_thread = CaptureThread(self.frame_queue)
        self.infererence_thread = InferenceThread(self.frame_queue)

        self.infererence_thread.result_ready.connect(self.update_image)
        self.capture_thread.start()
        self.infererence_thread.start()

    @pyqtSlot(np.ndarray, float, float, int)
    def update_image(self, frame_bgr, fps, latency, score):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        self.label.clear()
        self.label.setPixmap(pixmap.scaled(
            self.label.size(),
            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            Qt.TransformationMode.SmoothTransformation
        ))

    # Press Q to quit
    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Q, Qt.Key.Key_Escape):
            self.close()

    def closeEvent(self, event):
        self.capture_thread.stop()
        self.infererence_thread.stop()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = HandBounceApp()
    win.show()
    sys.exit(app.exec())