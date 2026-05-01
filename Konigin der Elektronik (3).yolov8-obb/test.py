from ultralytics import YOLO
import cv2

# carrega modelo
model = YOLO("runs/segment/train3/weights/best.pt")

# lê imagem corretamente
img = cv2.imread("frame3.jpg")

# faz inferência
results = model(img)

# desenha resultado
annotated = results[0].plot()

# mostra com OpenCV (evita erro do GTK)
cv2.imshow("resultado", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()
