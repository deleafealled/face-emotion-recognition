# Face Emotion Recognition (FER-2013 + OpenCV)

Классификация эмоций по лицам на 7 классов (`angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`) на базе датасета FER-2013 и модели `resnet18` (`timm`) с детекцией лиц через OpenCV Haar Cascade.

## Датасет и обучение

- Источник: HuggingFace `Jeneral/fer-2013` (train: 25 117, val: 5 380, test: 5 390 изображений, приведены к 112x112 RGB).
- Дисбаланс классов компенсирован взвешиванием функции потерь `CrossEntropyLoss` обратно пропорционально частоте классов.
- Обучение: 15 эпох на NVIDIA GeForce RTX 4060 Ti, `batch_size=128`, `AdamW(lr=3e-4, weight_decay=1e-4)`, `CosineAnnealingLR`, mixed precision (`torch.amp.autocast("cuda")`).

## Результаты на test-выборке

Итоговые метрики (`5 390` изображений):
- Test Accuracy: **0.6323** (63.23%)
- Test Macro-F1: **0.6114** (61.14%)

| Класс | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| angry | 0.5360 | 0.5497 | 0.5428 | 744 |
| disgust | 0.5179 | 0.6988 | 0.5949 | 83 |
| fear | 0.4855 | 0.4135 | 0.4466 | 769 |
| happy | 0.8803 | 0.8228 | 0.8506 | 1349 |
| sad | 0.4888 | 0.5279 | 0.5076 | 913 |
| surprise | 0.6981 | 0.7770 | 0.7354 | 601 |
| neutral | 0.5975 | 0.6058 | 0.6016 | 931 |

### Графики и пример детекции

![Кривые обучения](results/training_curves.png)

![Матрица ошибок](results/confusion_matrix.png)

![Пример предсказания](results/sample_prediction.jpg)

## Установка и запуск

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Обучение и оценка:

```powershell
python train.py
python evaluate.py
```

Инференс на изображении и с веб-камеры:

```powershell
# Детекция лица через Haar Cascade + классификация эмоции
python detect.py --image photo.jpg --output out.jpg

# Без детекции лица (на весь кадр)
python detect.py --image face_crop.jpg --no-face-detect

# Режим веб-камеры (выход по клавише q)
python detect.py --webcam
```

Тесты:

```powershell
pytest -v
```
