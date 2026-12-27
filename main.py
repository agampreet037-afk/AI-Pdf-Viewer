import tkinter as tk
from tkinter import filedialog
import cv2
import fitz
import mediapipe as mp
import time
import math
from PIL import Image, ImageTk
from collections import deque
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarksConnections


class AIPDFController:

    def __init__(self, root):

        self.root = root
        self.root.title("AI Gesture PDF Controller")
        self.root.geometry("1200x850")
        self.root.configure(bg="#202020")

        # PDF variables
        self.doc = None
        self.page_number = 0
        self.pdf_photo = None

        # Gesture variables
        self.positions = deque(maxlen=8)
        self.threshold = 0.10
        self.cooldown = 1.0
        self.last_gesture_time = 0
        self.gesture = "Waiting for hand"

        self.camera_running = True
        self.is_paused = False

        self.static_gesture_start = None
        self.static_gesture_last = None

        self.static_gesture_duration = 1.0
        self.static_gesture_cooldown = 1.5

        self.last_static_gesture_time = 0

        self.navigation_cooldown = 2.0

        #Zoom variables

        self.zoom = 1.0
        self.zoom_step = 0.2
        self.min_zoom = 0.5
        self.max_zoom = 3.0



   
        # -----------------------------
        # MEDIAPIPE INITIALIZATION
        # -----------------------------

        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path="hand_landmarker.task"
            ),
            running_mode=RunningMode.VIDEO,
            num_hands=1
        )

        self.detector = HandLandmarker.create_from_options(options)

        self.connections = HandLandmarksConnections.HAND_CONNECTIONS

        # Webcam
        self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            self.detector.close()
            raise RuntimeError("Could not open webcam")

        # -----------------------------
        # USER INTERFACE
        # -----------------------------

        toolbar = tk.Frame(root, bg="#303030")
        toolbar.pack(fill="x")

        tk.Button(
            toolbar,
            text="Open PDF",
            command=self.open_pdf
        ).pack(side="left", padx=10, pady=10)

        tk.Button(
            toolbar,
            text="Previous",
            command=self.previous_page
        ).pack(side="left", padx=5)

        tk.Button(
            toolbar,
            text="Next",
            command=self.next_page
        ).pack(side="left", padx=5)

        self.page_label = tk.Label(
            toolbar,
            text="No PDF opened",
            fg="white",
            bg="#303030",
            font=("Arial", 12)
        )
        self.page_label.pack(side="right", padx=20)

        # Main content area
        content = tk.Frame(root, bg="#202020")
        content.pack(fill="both", expand=True)

        # PDF display
        self.pdf_canvas = tk.Canvas(
            content,
            bg="#404040",
            highlightthickness=0
        )
        # Vertical scrollbar
        self.v_scrollbar = tk.Scrollbar(
            content,
            orient="vertical",
            command=self.pdf_canvas.yview
        )

        # Horizontal scrollbar
        self.h_scrollbar = tk.Scrollbar(
            content,
            orient="horizontal",
            command=self.pdf_canvas.xview
        )

        # Connect scrollbars to canvas
        self.pdf_canvas.configure(
            yscrollcommand=self.v_scrollbar.set,
            xscrollcommand=self.h_scrollbar.set
        )

        # Position widgets
        self.pdf_canvas.grid(row=0, column=0, sticky="nsew")
        self.v_scrollbar.grid(row=0, column=1, sticky="ns")
        self.h_scrollbar.grid(row=1, column=0, sticky="ew")

        # Allow canvas to expand
        content.grid_rowconfigure(0, weight=1)
        content.grid_columnconfigure(0, weight=1)
        # Webcam display
        self.camera_label = tk.Label(
            self.root,
            bg="black",
            bd=2,
            relief="solid"
        )

        self.camera_label.place(
            relx=0.98,
            rely=0.97,
            anchor="se",
            width=240,
            height=180
        )

        # Gesture status
        self.status_label = tk.Label(
            root,
            text="Gesture: Waiting for hand",
            fg="#00FF88",
            bg="#202020",
            font=("Arial", 14)
        )
        self.status_label.pack(pady=10)

        # Keyboard controls
        self.root.bind(
            "<Right>",
            lambda event: self.next_page()
        )

        self.root.bind(
            "<Left>",
            lambda event: self.previous_page()
        )
        #Key Bindings
        self.root.bind("+", self.zoom_in)
        self.root.bind("=", self.zoom_in)
        self.root.bind("-", self.zoom_out)
        self.root.bind("0", self.reset_zoom)

        self.root.bind(
            "<Configure>",
            self.on_resize
        )
        #mouse scrolling
        self.pdf_canvas.bind(
            "<MouseWheel>",
            self.touchpad_scroll
        )

        self.pdf_canvas.bind(
            "<Shift-MouseWheel>",
            self.touchpad_horizontal_scroll
        )
        # Start webcam processing
        self.update_camera()

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close_application
        )

    # -----------------------------
    # PDF FUNCTIONS
    # -----------------------------

    def open_pdf(self):

        path = filedialog.askopenfilename(
            filetypes=[("PDF Files", "*.pdf")]
        )

        if path:
            new_doc = fitz.open(path)

            if self.doc:
                self.doc.close()

            self.doc = new_doc
            self.page_number = 0

            self.show_page()

    def zoom_in(self, event=None):
        if self.zoom < self.max_zoom:
            self.zoom = min(self.zoom + self.zoom_step, self.max_zoom)
            self.show_page()


    def zoom_out(self, event=None):
        if self.zoom > self.min_zoom:
            self.zoom = max(self.zoom - self.zoom_step, self.min_zoom)
            self.show_page()


    def reset_zoom(self, event=None):
        self.zoom = 1.0
        self.show_page()

    def touchpad_scroll(self, event):
        # Vertical scrolling
        self.pdf_canvas.yview_scroll(
            int(-event.delta / 120), "units"
        )


    def touchpad_horizontal_scroll(self, event):
        # Horizontal scrolling
        self.pdf_canvas.xview_scroll(
            int(-event.delta / 120), "units"
        )

    def show_page(self):

        if self.doc is None:
            return

        page = self.doc.load_page(self.page_number)

        # Render PDF using current zoom level
        matrix = fitz.Matrix(self.zoom, self.zoom)
        pix = page.get_pixmap(matrix=matrix)

        image = Image.frombytes(
            "RGB",
            [pix.width, pix.height],
            pix.samples
        )

        # Get canvas dimensions
        canvas_width = max(self.pdf_canvas.winfo_width(), 500)
        canvas_height = max(self.pdf_canvas.winfo_height(), 500)

        # Clear previous PDF
        self.pdf_canvas.delete("all")

        # Display image at its actual rendered size
        self.pdf_photo = ImageTk.PhotoImage(image)

        # Keep PDF centered
        self.pdf_canvas.create_image(
            0,
            0,
            image=self.pdf_photo,
            anchor="nw"
        )


        # Update scrollable area
        self.pdf_canvas.configure(
            scrollregion=self.pdf_canvas.bbox("all")
        )

        # Update page information
        self.page_label.config(
            text=f"Page {self.page_number + 1} / {len(self.doc)}"
        )

    def next_page(self):

        if self.doc and self.page_number < len(self.doc) - 1:

            self.page_number += 1
            self.show_page()

    def previous_page(self):

        if self.doc and self.page_number > 0:

            self.page_number -= 1
            self.show_page()

    def on_resize(self, event):

        if event.widget == self.root and self.doc:
            self.show_page()





    # -----------------------------
    # GESTURE RECOGNITION
    # -----------------------------

    def recognize_gesture(self, hand):
        wrist_x = hand[0].x
        self.positions.append(wrist_x)

        if len(self.positions) < self.positions.maxlen:
            return None

        now = time.monotonic()

        # Cooldown after the previous page navigation
        if now - self.last_gesture_time < self.navigation_cooldown:
            self.positions.clear()
            return None

        movement = self.positions[-1] - self.positions[0]

        if movement > self.threshold:
            self.last_gesture_time = now
            self.positions.clear()
            return "LEFT"

        elif movement < -self.threshold:
            self.last_gesture_time = now
            self.positions.clear()
            return "RIGHT"

        return None

    
    def detect_static_gesture(self, hand):

        index_up = hand[8].y < hand[6].y
        middle_up = hand[12].y < hand[10].y
        ring_up = hand[16].y < hand[14].y
        little_up = hand[20].y < hand[18].y

        four_up = (
            index_up and middle_up and
            ring_up and little_up
        )

        four_down = (
            not index_up and
            not middle_up and
            not ring_up and
            not little_up
        )

        thumb_distance = math.dist(
            (hand[4].x, hand[4].y),
            (hand[5].x, hand[5].y)
        )

        if four_up and thumb_distance > 0.12:
            return "OPEN_PALM"

        if four_down and hand[4].y < hand[3].y - 0.05:
            return "THUMBS_UP"

        if index_up and not middle_up and not ring_up and not little_up:
            return "INDEX"

        return "OTHER"
    def handle_static_gesture(self, gesture):
        now = time.monotonic()

        # Reset timer when the gesture changes
        if gesture != self.static_gesture_last:
            self.static_gesture_last = gesture
            self.static_gesture_start = now
            return None

        # Gesture must be held for 1 second
        if now - self.static_gesture_start < self.static_gesture_duration:
            return None

        # Prevent repeated triggers
        if now - self.last_static_gesture_time < self.static_gesture_cooldown:
            return None

        # Open palm = PAUSE
        if gesture == "OPEN_PALM" and not self.is_paused:
            self.is_paused = True
            self.last_static_gesture_time = now
            return "PAUSED"

        # Thumbs up = RESUME
        if gesture == "THUMBS_UP" and self.is_paused:
            self.is_paused = False
            self.last_static_gesture_time = now
            return "RESUMED"

        return None

    # -----------------------------
    # WEBCAM PROCESSING
    # -----------------------------

    def update_camera(self):
        success, frame = self.cap.read()

        if success:
            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = time.monotonic_ns() // 1_000_000
            result = self.detector.detect_for_video(mp_image, timestamp)

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]

                # Draw hand landmarks
                for landmark in hand:
                    h, w, _ = frame.shape
                    cx = int(landmark.x * w)
                    cy = int(landmark.y * h)
                    cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

                # Draw hand connections
                for connection in HandLandmarksConnections.HAND_CONNECTIONS:
                    start = hand[connection.start]
                    end = hand[connection.end]

                    h, w, _ = frame.shape

                    start_point = (
                        int(start.x * w),
                        int(start.y * h)
                    )

                    end_point = (
                        int(end.x * w),
                        int(end.y * h)
                    )

                    cv2.line(
                        frame,
                        start_point,
                        end_point,
                        (255, 0, 0),
                        2
                    )

                # Identify the hand gesture
                static_gesture = self.detect_static_gesture(hand)

                # OPEN PALM: pause navigation
                # THUMBS UP: resume navigation
                if static_gesture in ("OPEN_PALM", "THUMBS_UP"):

                    self.positions.clear()

                    action = self.handle_static_gesture(static_gesture)

                    if action == "PAUSED":
                        self.gesture = "NAVIGATION PAUSED"

                    elif action == "RESUMED":
                        self.gesture = "NAVIGATION RESUMED"

                    elif self.is_paused:
                        self.gesture = "PAUSED"

                    else:
                        self.gesture = "HOLD GESTURE"

                # If paused, ignore navigation gestures
                elif self.is_paused:

                    self.positions.clear()
                    self.static_gesture_last = None
                    self.gesture = "PAUSED - THUMBS UP TO RESUME"

                # INDEX FINGER: allow page navigation
                elif static_gesture == "INDEX":

                    self.static_gesture_last = None

                    detected = self.recognize_gesture(hand)

                    if detected == "RIGHT":
                        self.next_page()
                        self.gesture = "NEXT PAGE"

                    elif detected == "LEFT":
                        self.previous_page()
                        self.gesture = "PREVIOUS PAGE"

                # Any other gesture
                else:

                    self.positions.clear()
                    self.static_gesture_last = None
                    self.gesture = "SHOW A GESTURE"

            else:
                self.positions.clear()
                self.static_gesture_last = None
                self.gesture = "NO HAND DETECTED"

            # Update status label
            if self.is_paused:
                self.status_label.config(
                    text="PAUSED | Show thumbs up to resume",
                    fg="#FFAA33"
                )
            else:
                self.status_label.config(
                    text=f"ACTIVE | {self.gesture}",
                    fg="#00FF88"
                )

            # Display webcam frame
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            img = img.resize((240, 180), Image.Resampling.LANCZOS)
            imgtk = ImageTk.PhotoImage(image=img)

            self.camera_label.imgtk = imgtk
            self.camera_label.configure(image=imgtk)

        # Run update_camera again
        self.root.after(15, self.update_camera)

    # -----------------------------
    # CLOSE APPLICATION
    # -----------------------------

    def close_application(self):

        self.camera_running = False

        self.cap.release()
        self.detector.close()

        if self.doc:
            self.doc.close()

        self.root.destroy()


# -----------------------------
# RUN APPLICATION
# -----------------------------

root = tk.Tk()

app = AIPDFController(root)

root.mainloop()
