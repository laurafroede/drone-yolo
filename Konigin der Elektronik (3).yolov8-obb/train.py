from ultralytics import YOLO

# carrega modelo pré-treinado de segmentação (leve)
model = YOLO("yolov8n-seg.pt")

# treino
model.train(
    data="data.yaml",
    epochs=120,
    fliplr=0.7,
    flipud=0.3,
    degrees=10,
    translate=0.1,
    scale=0.3,
)
