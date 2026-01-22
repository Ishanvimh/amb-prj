from ultralytics import YOLO
import cv2

ambulance_count = 0
TRIGGER_FRAMES = 5   # how many frames needed to confirm ambulance

# Load YOLO model
model = YOLO("yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO on frame
    results = model(frame)

    # Draw boxes on frame
    annotated_frame = results[0].plot()

    ambulance_found_in_frame = False   # IMPORTANT FLAG

    # ---- DETECTION LOGIC ----
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls]

            print(label, conf)

            # Treat bus/truck as ambulance proxy
            if (label == "bus" or label == "truck") and conf > 0.6:
                ambulance_found_in_frame = True

    # ---- CONSECUTIVE FRAME LOGIC ----
    if ambulance_found_in_frame:
        ambulance_count += 1
    else:
        ambulance_count = 0

    # ---- TRIGGER CONDITION ----
    if ambulance_count >= TRIGGER_FRAMES:
        print("🚦 PRIORITY TRIGGERED – AMBULANCE CONFIRMED")
        cv2.putText(
            annotated_frame,
            "PRIORITY TRIGGERED",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    cv2.imshow("Ambulance Detection", annotated_frame)

    # Exit key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up
cap.release()
cv2.destroyAllWindows()
