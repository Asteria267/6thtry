import cv2
import mediapipe as mp
import pygame
import os

# 1. SETUP
pygame.mixer.init()
mp_face_mesh = mp.solutions.face_mesh
# Landmark 468 is the Iris—this allows for precise vertical nodding
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

# Use your rock.mp3 file
MUSIC = "rock.mp3"
if os.path.exists(MUSIC):
    pygame.mixer.music.load(MUSIC)
else:
    print("⚠️ Music file not found! Make sure rock.mp3 is in the same folder.")

cap = cv2.VideoCapture(0)
is_playing = False
GAZE_THRESHOLD = 0.02  # Sensitivity: 0.02 means a slight downward nod triggers music

while True:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    
    # Process FaceMesh
    results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        
        # MENTOR'S LOGIC: Vertical tracking (Y-Axis)
        # Difference between Iris (468) and Nose tip (1)
        gaze_offset = landmarks[468].y - landmarks[1].y
        
        if gaze_offset > GAZE_THRESHOLD: # DOWN
            if not is_playing:
                pygame.mixer.music.play(-1)
                is_playing = True
        else: # UP/LEVEL
            if is_playing:
                pygame.mixer.music.pause()
                is_playing = False

        # Visual Feedback: Green dots (The "FaceMesh" proof)
        for lm in landmarks:
            ih, iw, _ = frame.shape
            cv2.circle(frame, (int(lm.x*iw), int(lm.y*ih)), 1, (0, 255, 0), -1)
        
        # Display Status
        status = "ROCKING" if is_playing else "IDLE"
        cv2.putText(frame, f"Nod: {gaze_offset:.4f}", (10, 30), 1, 1, (255,255,255), 2)
        cv2.putText(frame, status, (10, 70), 1, 2, (0, 255, 0), 3)

    cv2.imshow("RockLook Day 01 - Submission", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
