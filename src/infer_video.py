import cv2
from ultralytics import YOLO

model = YOLO("../models/best.pt")
cap = cv2.VideoCapture("../data/sample_videos.mp4")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.3)[0]

    for box in results.boxes:
        x1,y1,x2,y2 = map(int, box.xyxy[0])
        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

    cv2.imshow("CCTV Detection", frame)
    if cv2.waitKey(1)==27:
        break

cap.release()
cv2.destroyAllWindows()
