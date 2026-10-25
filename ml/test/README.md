# Выявление мошеннических транзакций — CLI-прототип

## Запуск в PowerShell

Из корня репозитория:

```powershell
cd ml/test
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/download_data.py
python src/train.py
python src/predict.py --random
python src/predict.py --random --count 10
python src/predict.py --index 541
```

Если активация окружения запрещена настройками PowerShell, вместо `python`
используйте `.\.venv\Scripts\python.exe`; активация не обязательна.

## Файлы и данные

- `src/download_data.py` — скачивает и проверяет датасет.
- `src/train.py` — обучает StandardScaler + Logistic Regression и выводит метрики.
- `src/predict.py` — проверяет транзакции; индексы строк начинаются с 0.
- `src/common.py` — общие пути и проверка CSV.
- `data/raw/creditcard.csv` — исходные данные, исключены из Git.
- `data/processed/` — резерв для последующих этапов; сейчас обработка внутри Pipeline.
- `models/logistic_regression.joblib` — модель вместе со scaler, исключена из Git.
- `models/metrics.json` — результаты оценки на тестовой выборке.

Источник: Credit Card Fraud Detection (Worldline / ULB),
[страница датасета](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
Автоматическая загрузка с [зеркала TensorFlow](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv),
используемого в [официальном руководстве](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data).
Ключи API не нужны. Если загрузка не удалась, скачайте `creditcard.csv`
со страницы датасета и положите в `data/raw/`.

CSV: `Time`, `V1`…`V28`, `Amount`, `Class`; 30 числовых признаков.
`Class = 0` — Normal transaction; `Class = 1` — Fraud transaction.
Пропуски, бесконечности, нечисловые значения и неправильная схема отклоняются.

## Оценка и риск

Разбиение 80/20, `stratify=y`, `random_state=42`. Scaler обучается только на
обучающей выборке. Logistic Regression: `class_weight="balanced"`,
`max_iter=1000`, `random_state=42`. Precision, Recall и F1 относятся к Fraud;
ROC-AUC считается по вероятностям. Confusion matrix: строки — настоящий класс,
столбцы — предсказанный; порядок Normal, Fraud.

Risk Score = `round(predict_proba(Fraud) * 100)`:
0–30 → LOW / NORMAL; 31–70 → MEDIUM / REVIEW REQUIRED;
71–100 → HIGH / SUSPICIOUS. `Detected fraud` в таблице — число HIGH.
Метрики обучения используют стандартный `predict`, поэтому их порог отличается
от HIGH. Выход модели с balanced-весами не является откалиброванной вероятностью
реального мошенничества; Risk Score здесь — демонстрационный показатель.

CLI выбирает строки из всего датасета, включая обучающие: это демонстрация,
а независимые метрики выводит `train.py` на отложенных 20%.
Actual class показывается только благодаря разметке и не передаётся модели.
Загружайте joblib только из доверенного источника (например, созданный `train.py`).

Проверки валидации данных и границ риска:
`python -m unittest discover -s tests -v`.
