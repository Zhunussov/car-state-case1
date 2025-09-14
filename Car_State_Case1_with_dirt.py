# ================================================================
# Car State Detector (с грязью)
# ================================================================
# ⚡ Этот скрипт готов к использованию. Не нужно тренировать.
# Скачайте модель вручную (car_model_with_dirt.pt) и положите рядом с кодом.
# ================================================================

!pip install ultralytics roboflow gradio -q

from ultralytics import YOLO
import gradio as gr
import os, csv, shutil

# ================================================================
# Пути к файлам
# ================================================================
model_path = "car_model_with_dirt.pt"  # заранее обученная модель с грязью
test_folder = "/content/test_images"   # положи фото сюда
output_folder = "/content/test_results"
csv_path = "/content/predictions_case1_with_dirt.csv"
os.makedirs(output_folder, exist_ok=True)

# ================================================================
# Загружаем модель
# ================================================================
model = YOLO(model_path)
print("Модель загружена:", model_path)

# ================================================================
# Классы
# ================================================================
class_names = ['scratch','dent','corrosion','dirt']

# ================================================================
# Тест на фото и CSV
# ================================================================
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image"] + class_names)
    for img_file in os.listdir(test_folder):
        img_path = os.path.join(test_folder, img_file)
        res = model(img_path, imgsz=640, conf=0.25)
        counts = {name:0 for name in class_names}
        for box in res[0].boxes.data.tolist():
            cls_id = int(box[5])
            counts[class_names[cls_id]] += 1
        writer.writerow([img_file] + [counts[n] for n in class_names])
        # сохраняем картинки с боксами
        res[0].save(filename=os.path.join(output_folder,img_file))

print("CSV с предсказаниями готов:", csv_path)
print("Тестовые изображения сохранены в:", output_folder)

# ================================================================
# Gradio интерфейс
# ================================================================
def detect_car(img):
    results = model(img, imgsz=640, conf=0.25)
    results[0].save(filename="result.jpg")
    return "result.jpg"

demo = gr.Interface(
    fn=detect_car,
    inputs=gr.Image(type="filepath"),
    outputs=gr.Image(type="filepath"),
    title="Car Damage & Dirt Detector",
    description="Загрузи фото машины — модель найдёт царапины, вмятины, ржавчину и грязь."
)

demo.launch(debug=True, share=True)
