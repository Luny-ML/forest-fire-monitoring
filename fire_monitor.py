"""
Мониторинг лесных пожаров с использованием предобученной модели компьютерного зрения.

Прототип системы, которая анализирует изображения и обнаруживает признаки
лесных пожаров (огонь и дым) с помощью готовой модели YOLO с Hugging Face.
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


# ============================================================
# Константы
# ============================================================

# Предобученная модель для обнаружения лесных пожаров
MODEL_NAME = "rabahdev/fire-smoke-yolov8n"

# Классы, которые считаются критическими (огонь и дым)
CRITICAL_CLASSES = {"fire", "smoke", "Fire", "Smoke", "fire-smoke"}


# ============================================================
# Функции
# ============================================================

def load_model(model_name: str = MODEL_NAME) -> YOLO:
    """
    Загружает предобученную модель с Hugging Face.
    """
    from huggingface_hub import hf_hub_download

    print(f"Загрузка предобученной модели: {model_name}")

    # Пробуем разные возможные имена файлов весов
    possible_files = ["best.pt", "last.pt", "weights/best.pt", "model.pt"]

    weights_path = None
    for filename in possible_files:
        try:
            weights_path = hf_hub_download(repo_id=model_name, filename=filename)
            print(f"Найден файл весов: {filename}")
            break
        except Exception:
            continue

    if weights_path is None:
        raise FileNotFoundError(
            f"Не удалось найти файл весов в репозитории {model_name}."
        )

    model = YOLO(weights_path)
    print("Модель успешно загружена.")
    print(f"Доступные классы: {model.names}")
    return model


def analyze_image(model: YOLO, image_path: str, conf: float = 0.25) -> dict:
    """
    Анализирует одно изображение на наличие огня и дыма.
    """
    import cv2
    from pathlib import Path

    print(f"\nАнализ изображения: {image_path}")

    # Создаём папку для результатов
    output_dir = Path("runs")
    output_dir.mkdir(exist_ok=True)

    # Запуск предсказания
    results = model.predict(
        source=image_path,
        conf=conf,
        save=False,
        verbose=False
    )

    # Сбор информации об обнаруженных объектах
    detections = []
    fire_detected = False

    for result in results:
        # Сохраняем изображение с боксами
        annotated = result.plot()
        output_path = output_dir / Path(image_path).name
        cv2.imwrite(str(output_path), annotated)

        if result.boxes is not None and len(result.boxes) > 0:
            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = model.names[class_id]

                detection = {
                    "class": class_name,
                    "confidence": round(confidence, 3),
                    "bbox": box.xyxy[0].tolist()
                }
                detections.append(detection)

                if class_name.lower() in {c.lower() for c in CRITICAL_CLASSES}:
                    fire_detected = True

    analysis_result = {
        "image": image_path,
        "fire_detected": fire_detected,
        "detections_count": len(detections),
        "detections": detections
    }

    return analysis_result


def print_alert(result: dict):
    """
    Выводит оповещение на основе результатов анализа.
    """
    print("-" * 50)
    if result["fire_detected"]:
        print("⚠️  ВНИМАНИЕ: ОБНАРУЖЕНЫ ПРИЗНАКИ ПОЖАРА!")
        print(f"   Изображение: {result['image']}")
        print(f"   Количество объектов: {result['detections_count']}")
        for det in result["detections"]:
            print(f"   → {det['class']} (уверенность: {det['confidence']})")
    else:
        print("✅  Признаков пожара не обнаружено.")
        print(f"   Изображение: {result['image']}")
    print("-" * 50)


def analyze_folder(model: YOLO, folder_path: str, conf: float = 0.25):
    """
    Анализирует все изображения в указанной папке.
    """
    folder = Path(folder_path)
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}

    images = [f for f in folder.iterdir() if f.suffix.lower() in image_extensions]

    if not images:
        print(f"В папке {folder_path} не найдено изображений.")
        return

    print(f"Найдено изображений: {len(images)}")

    fire_count = 0
    for img_path in images:
        result = analyze_image(model, str(img_path), conf)
        print_alert(result)
        if result["fire_detected"]:
            fire_count += 1

    print("\n" + "=" * 50)
    print(f"ИТОГО: проанализировано {len(images)} изображений")
    print(f"Обнаружено пожаров: {fire_count}")
    print("=" * 50)


def main():
    """
    Основная функция запуска мониторинга.
    """
    parser = argparse.ArgumentParser(
        description="Мониторинг лесных пожаров с помощью предобученной модели"
    )
    parser.add_argument("--image", type=str, help="Путь к одному изображению")
    parser.add_argument("--folder", type=str, help="Путь к папке с изображениями")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Порог уверенности (по умолчанию 0.25)")

    args = parser.parse_args()

    # Загружаем модель
    model = load_model()

    # Запускаем анализ
    if args.image:
        result = analyze_image(model, args.image, args.conf)
        print_alert(result)
    elif args.folder:
        analyze_folder(model, args.folder, args.conf)
    else:
        print("Укажите --image или --folder")
        print("Пример: python fire_monitor.py --folder images")


if __name__ == "__main__":
    main()
