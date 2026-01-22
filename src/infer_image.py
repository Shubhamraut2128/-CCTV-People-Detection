import cv2
from ultralytics import YOLO

model = YOLO("../models/best.pt")

img = cv2.imread("../data/sample_images.jpg")
results = model(img, conf=0.3)[0]

for box in results.boxes:
    x1,y1,x2,y2 = map(int, box.xyxy[0])
    cv2.rectangle(img,(x1,y1),(x2,y2),(0,255,0),2)

cv2.imshow("Image Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
