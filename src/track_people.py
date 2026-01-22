import cv2
from ultralytics import YOLO

model = YOLO("../models/best.pt")
cap = cv2.VideoCapture("../data/sample_videos/cctv.mp4")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(
        frame,
        conf=0.3,
        persist=True,
        tracker="bytetrack.yaml"
    )[0]

    if results.boxes.id is not None:
        for box, tid in zip(results.boxes.xyxy, results.boxes.id):
            x1,y1,x2,y2 = map(int, box)
            cv2.putText(frame,f"ID:{int(tid)}",(x1,y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

    cv2.imshow("Tracking", frame)
    if cv2.waitKey(1)==27:
        break

cap.release()
cv2.destroyAllWindows()
