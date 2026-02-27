import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import cv2
import mediapipe as mp
import pyautogui
import time
import tkinter as tk
from tkinter import font

# ====================== GLOBALS ======================
cam = cv2.VideoCapture(0)
face_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)

prev_eye_x = prev_eye_y = None
sensitivity = 20
smoothing_factor = 0.2
smoothed_dx = smoothed_dy = 0

# ---- SAFETY LIMITS (FIX FOR FAILSAFE ERROR) ----
MAX_MOVE = 40       # max pixels per frame
DEAD_ZONE = 0.2     # ignore micro movements


left_click_threshold = 0.01
right_click_threshold = 0.01

last_left_click = last_right_click = 0
click_cooldown = 1.0

keyboard_trigger_start = None
keyboard_open = False
keyboard_window = None

root = tk.Tk()
root.withdraw()

# ------------------- KEYBOARD SETTINGS -------------------
NAVIGATION_THRESHOLD = 12.0
NAVIGATION_COOLDOWN = 0.65
CURSOR_SENSITIVITY = 16

LEFT_BLINK_THRESH = 0.012
RIGHT_BLINK_THRESH = 0.012
CLICK_COOLDOWN = 0.8

prev_cx = prev_cy = None
last_nav_time = 0
last_nav_select_time = 0

current_row = 0
current_col = 0
button_map = []

KEY_NORMAL_BG = "#30DE73"
KEY_NORMAL_FG = "#000000"
HIGHLIGHT_BG = "#e96309"
HIGHLIGHT_FG = "#FFFFFF"
FLASH_BG = "#FFFF00"
FLASH_FG = "#000000"

KEY_ROWS = [
    ["Q","W","E","R","T","Y","U","I","O","P"],
    ["A","S","D","F","G","H","J","K","L"],
    ["Z","X","C","V","B","N","M"],
    ["Space","Backspace","Save & Close"]
]

# ------------------- KEYBOARD HELPERS -------------------
def highlight_current():
    for item in button_map:
        btn = item['btn']
        if item['coords'] == (current_row, current_col):
            btn.config(bg=HIGHLIGHT_BG, fg=HIGHLIGHT_FG)
        else:
            bg, fg = KEY_NORMAL_BG, KEY_NORMAL_FG
            if "Backspace" in btn.cget("text"):
                bg, fg = "#ff4444", "white"
            elif "SAVE" in btn.cget("text"):
                bg, fg = "#44aa44", "white"
            btn.config(bg=bg, fg=fg)

def move_to(direction):
    global current_row, current_col, last_nav_time
    now = time.time()
    if now - last_nav_time < NAVIGATION_COOLDOWN:
        return
    last_nav_time = now

    if direction == "UP":
        current_row = max(0, current_row - 1)
    elif direction == "DOWN":
        current_row = min(len(KEY_ROWS)-1, current_row + 1)
    elif direction == "LEFT":
        current_col = max(0, current_col - 1)
    elif direction == "RIGHT":
        current_col = min(len(KEY_ROWS[current_row]) - 1, current_col + 1)

    highlight_current()

def select_key():
    global last_nav_select_time
    now = time.time()
    if now - last_nav_select_time < CLICK_COOLDOWN:
        return
    last_nav_select_time = now

    for item in button_map:
        if item['coords'] == (current_row, current_col):
            btn = item['btn']
            btn.config(bg=FLASH_BG, fg=FLASH_FG)
            btn.after(200, highlight_current)
            btn.invoke()
            break

# ------------------- LAUNCH KEYBOARD -------------------
def launch_keyboard():
    global keyboard_open, keyboard_window, button_map
    global current_row, current_col, smoothed_dx, smoothed_dy

    if keyboard_open:
        return

    # RESET DRIFT (IMPORTANT FIX)
    smoothed_dx = smoothed_dy = 0

    keyboard_open = True
    current_row = current_col = 0
    button_map.clear()

    keyboard_window = tk.Toplevel(root)
    keyboard_window.title("Eye Keyboard")
    keyboard_window.geometry("1600x900")
    keyboard_window.configure(bg="black")
    keyboard_window.attributes("-topmost", True)

    text_area = tk.Text(
        keyboard_window, height=6,
        font=("Consolas",26,"bold"),
        bg="black", fg="#30DE73", bd=0
    )
    text_area.pack(fill=tk.X, padx=30, pady=20)

    kb_frame = tk.Frame(keyboard_window, bg="black")
    kb_frame.pack(expand=True)

    btn_font = font.Font(size=23, weight="bold")

    for r, row in enumerate(KEY_ROWS):
        rf = tk.Frame(kb_frame, bg="black")
        rf.pack(pady=10)

        for c, key in enumerate(row):
            if key == "Space":
                btn = tk.Button(rf, text="SPACE", width=38, height=2,
                                font=btn_font, bg=KEY_NORMAL_BG,
                                command=lambda ta=text_area: ta.insert(tk.END," "))
            elif key == "Backspace":
                btn = tk.Button(rf, text="BACKSPACE", width=16, height=2,
                                font=btn_font, bg="#ff4444", fg="white",
                                command=lambda ta=text_area: ta.delete("end-2c", tk.END))
            elif key == "Save & Close":
                def close(ta=text_area, win=keyboard_window):
                    with open("eye_notes.txt","w",encoding="utf-8") as f:
                        f.write(ta.get("1.0",tk.END))
                    win.destroy()
                    globals()['keyboard_open'] = False
                btn = tk.Button(rf, text="SAVE & CLOSE", width=16, height=2,
                                font=btn_font, bg="#44aa44", fg="white",
                                command=close)
            else:
                btn = tk.Button(rf, text=key, width=8, height=2,
                                font=btn_font, bg=KEY_NORMAL_BG,
                                command=lambda k=key, ta=text_area: ta.insert(tk.END,k))

            btn.pack(side=tk.LEFT, padx=7)
            button_map.append({"btn":btn, "coords":(r,c)})

    keyboard_window.after(200, highlight_current)

# ====================== MAIN LOOP ======================
def process_frame():
    global prev_eye_x, prev_eye_y, smoothed_dx, smoothed_dy
    global keyboard_trigger_start, keyboard_open
    global last_left_click, last_right_click

    ret, frame = cam.read()
    if not ret:
        root.quit()
        return

    frame = cv2.flip(frame,1)
    rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    h,w,_ = frame.shape

    if results.multi_face_landmarks:
        lm = results.multi_face_landmarks[0].landmark
        cx = int((lm[468].x + lm[473].x)/2 * w)
        cy = int((lm[468].y + lm[473].y)/2 * h)

        if prev_eye_x is None:
            prev_eye_x, prev_eye_y = cx, cy

        dx, dy = cx-prev_eye_x, cy-prev_eye_y
        smoothed_dx += smoothing_factor*(dx-smoothed_dx)
        smoothed_dy += smoothing_factor*(dy-smoothed_dy)
        prev_eye_x, prev_eye_y = cx, cy

        left_closed = lm[145].y - lm[159].y < left_click_threshold
        right_closed = lm[374].y - lm[386].y < right_click_threshold
        both_closed = left_closed and right_closed
        now = time.time()

        if both_closed and not keyboard_open:
            keyboard_trigger_start = keyboard_trigger_start or now
            if now - keyboard_trigger_start >= 3:
                launch_keyboard()
                keyboard_trigger_start = None
        else:
            keyboard_trigger_start = None

        if keyboard_open:
            nav_dx = smoothed_dx * CURSOR_SENSITIVITY
            nav_dy = smoothed_dy * CURSOR_SENSITIVITY

            if abs(nav_dx) > NAVIGATION_THRESHOLD:
                move_to("RIGHT" if nav_dx > 0 else "LEFT")
                smoothed_dx = 0
            elif abs(nav_dy) > NAVIGATION_THRESHOLD:
                move_to("DOWN" if nav_dy > 0 else "UP")
                smoothed_dy = 0

            if left_closed:
                select_key()
        else:
            # ---- SAFE MOUSE MOVEMENT (FAILSAFE FIX) ----
            if abs(smoothed_dx) > DEAD_ZONE or abs(smoothed_dy) > DEAD_ZONE:
                move_x = max(-MAX_MOVE, min(MAX_MOVE, smoothed_dx*sensitivity))
                move_y = max(-MAX_MOVE, min(MAX_MOVE, smoothed_dy*sensitivity))
                pyautogui.moveRel(move_x, move_y)

            if left_closed and now-last_left_click>click_cooldown:
                pyautogui.click()
                last_left_click = now
            if right_closed and now-last_right_click>click_cooldown:
                pyautogui.click(button="right")
                last_right_click = now

    cv2.imshow("Eye Control", frame)
    if cv2.waitKey(1) == ord('q'):
        root.quit()

    root.after(1, process_frame)

# ====================== START ======================
process_frame()
root.mainloop()
cam.release()
cv2.destroyAllWindows()
