from ultralytics import YOLO


model = YOLO("yolo11n.pt")

results = model("../../Data/frame_0000.jpg")

for result in results:
    result.show()
