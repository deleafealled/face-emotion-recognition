# Face Emotion Recognition

Распознавание 7 эмоций по лицу (`angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`) на базе `ResNet18` (`timm`) и детектора лиц OpenCV Haar Cascade. Модель обучена на датасете FER-2013 и умеет работать как по отдельным фотографиям, так и с потоком веб-камеры.

## Структура

- `emotion_net/dataset.py` — загрузка FER-2013 с HuggingFace и трансформации изображений (`112x112`, RGB).
- `emotion_net/model.py` — инициализация `resnet18` на 7 классов.
- `train.py` — обучение на GPU с AMP и взвешиванием классов в функции потерь.
- `evaluate.py` — расчёт метрик на `test` и построение графиков в `results/`.
- `detect.py` — детекция лиц через OpenCV и классификация эмоций на фото или веб-камере.
- `weights/emotion_resnet18.pt` — сохранённые веса обученной модели.
- `tests/test_pipeline.py` — базовые проверки пайплайна на `pytest`.

## Данные и обучение

Использован датасет `Jeneral/fer-2013` (train: 25 117, val: 5 380, test: 5 390 изображений). Поскольку в FER-2013 классы сильно несбалансированы (например, для `disgust` примеров в разы меньше, чем для `happy`), в `CrossEntropyLoss` передаются веса классов, обратно пропорциональные их частоте в обучающей выборке.

Параметры обучения: 15 эпох на RTX 4060 Ti, `batch_size=128`, `AdamW(lr=3e-4, weight_decay=1e-4)`, `CosineAnnealingLR`, mixed precision (`torch.amp`).

## Результаты на test-выборке

Оценка на `5 390` тестовых изображениях (`results/metrics.json`):
- Test Accuracy: **63.23%** (`0.6323`)
- Test Macro-F1: **61.14%** (`0.6114`)

| Класс | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `angry` | 0.5360 | 0.5497 | 0.5428 | 744 |
| `disgust` | 0.5179 | 0.6988 | 0.5949 | 83 |
| `fear` | 0.4855 | 0.4135 | 0.4466 | 769 |
| `happy` | 0.8803 | 0.8228 | 0.8506 | 1349 |
| `sad` | 0.4888 | 0.5279 | 0.5076 | 913 |
| `surprise` | 0.6981 | 0.7770 | 0.7354 | 601 |
| `neutral` | 0.5975 | 0.6058 | 0.6016 | 931 |

Лучше всего модель определяет `happy` (F1 = 0.85) и `surprise` (F1 = 0.74). За счёт весов в лоссе редкий класс `disgust` (всего 83 примера в тесте) получил recall около 70%, а основные ошибки ожидаемо приходятся на близкие эмоции `fear` и `sad`.

![Кривые обучения](results/training_curves.png)

![Матрица ошибок](results/confusion_matrix.png)

![Пример предсказания](results/sample_prediction.jpg)

## Установка и запуск

Клонирование и настройка окружения (Python 3.12):

```powershell
git clone https://github.com/deleafealled/face-emotion-recognition.git
cd face-emotion-recognition
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Если планируется запускать только инференс на CPU без переобучения, можно поставить обычный `torch` без индекса `cu124`.

### Запуск детекции и классификации

Обработка фотографии (находит лица, рисует рамку, подписывает эмоцию и сохраняет результат):

```powershell
python detect.py --image photo.jpg --output out.jpg
```

Если на вход подаётся уже обрезанное лицо (например, срез из FER-2013), можно отключить Haar Cascade:

```powershell
python detect.py --image face_crop.jpg --no-face-detect
```

Запуск в реальном времени с веб-камеры (выход по клавише `q`):

```powershell
python detect.py --webcam
```

### Обучение, оценка и тесты

```powershell
python train.py
python evaluate.py
pytest -v
```
