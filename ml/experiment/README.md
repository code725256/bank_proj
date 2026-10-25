# Воспроизводимый ML-эксперимент антифрода

Этот каталог изолирован от сайта и серверной части. Эксперимент сравнивает четыре
модели на `base/creditcard.csv` и сохраняет проверяемые отчёты и локальные
модельные артефакты.

## Что делает скрипт

1. Проверяет точную схему `Time`, `V1`–`V28`, `Amount`, `Class`, числовые типы,
   конечность значений и наличие обоих классов.
2. Удаляет полные дубликаты **до** разбиения. В исходном файле 284 807 строк и
   1 081 полный дубликат; после очистки остаётся 283 726 строк.
3. Создаёт воспроизводимое stratified-разбиение 60% / 20% / 20%:
   train / validation / test (`random_state=42`).
4. Обучает Logistic Regression, Random Forest, HistGradientBoosting и LightGBM.
5. Для каждой модели выбирает порог только на validation: максимальный F1 при
   Recall Fraud не ниже 0.80. Это значение можно изменить через `--min-recall`.
6. Выбирает лучшую модель только по validation F1 (tie-break: PR-AUC, затем
   Precision), после чего считает финальные test-метрики для всех моделей.
7. Сохраняет каждую модель и отдельный `best_model.joblib`. Внутри joblib лежат
   pipeline, порог, схема признаков, hash датасета и параметры эксперимента.
8. Если установлен `shap`, строит global mean absolute SHAP importance лучшей
   модели. Отсутствие optional-зависимости не ломает обучение и явно отмечается
   в отчёте.

## Установка и запуск

Из корня репозитория:

```powershell
python -m pip install -r ml/experiment/requirements.txt
python ml/experiment/train_models.py
```

SHAP является необязательной зависимостью:

```powershell
python -m pip install -r ml/experiment/requirements-shap.txt
python ml/experiment/train_models.py
```

Быстрая проверка использует весь датасет, но уменьшает ансамбли:

```powershell
python ml/experiment/train_models.py --quick --skip-shap
```

Полезные параметры:

```text
--dataset PATH        другой путь к creditcard.csv
--output-dir PATH     другой каталог для reports/ и models/
--random-state N      seed всех разбиений и моделей
--min-recall 0.85     минимальный Recall Fraud при подборе порога
--shap-samples 500    число validation-строк для global SHAP
```

## Проверка системы и графики

После `train_models.py`:

```powershell
python ml/experiment/evaluate_system.py
python ml/experiment/make_figures.py
```

`evaluate_system.py` проверяет работающую систему через админ-API на временной базе:
Risk Score лучшей ULB-модели по уровням LOW/MEDIUM/HIGH и локальный SHAP для
найденной и пропущенной мошеннической операции; пакетный CSV из 1 000 новых
размеченных переводов (seed 2026, отличный от обучающего); все сценарии
тест-лаборатории; реакцию модели на усиление схемы при выключенной автоблокировке.
Результат — `reports/system_evaluation.json` и демо-файл
`data/batch_1000_synthetic_labelled.csv`.

`make_figures.py` строит `docs/figures/01…10_*.png`: дисбаланс, суммы по классам,
корреляции, сравнение моделей, PR-кривые, confusion matrix, global SHAP обеих
моделей, эскалацию Risk Score и точность верхней части пакетного списка.

## Результаты

- `reports/system_evaluation.json` — проверка системы целиком (см. выше).
- `reports/dataset_analysis.json` — размер, hash, пропуски, дубликаты, дисбаланс,
  статистики Amount и признаков, корреляции с классом.
- `reports/model_comparison.json` — split, политика порога, validation/test
  Precision, Recall, F1, ROC-AUC, PR-AUC, Brier score и confusion matrix.
- `reports/shap_global_importance.json` — global SHAP или причина пропуска.
- `models/*.joblib` — локальные артефакты; игнорируются Git и воспроизводятся
  повторным запуском.

Запуск unit-тестов:

```powershell
python -m unittest discover -s ml/experiment/tests -v
```

## Ограничение интерпретации

Публичный ULB-датасет является хорошим benchmark для бинарной классификации,
но `V1`–`V28` — анонимизированные PCA-компоненты. SHAP честно показывает вклад
этих компонент, `Time` и `Amount`, однако не может объяснить «нового получателя»,
«новое устройство» или «необычный город»: таких полей в датасете нет. Для
бизнес-объяснений модели нужен отдельный датасет переводов с клиентом,
получателем, устройством и историческими признаками.

`predict_proba` моделей с балансировкой классов не следует автоматически считать
калиброванной банковской вероятностью. Сохранённый порог оптимизирован по
validation; перед использованием Risk Score как вероятности нужна отдельная
калибровка на репрезентативных данных. Это видно на выбранной LightGBM: её
рабочий порог 0.973, а граница HIGH в Risk Score — 0.71, поэтому уровень HIGH
находит больше мошенничества (75 из 95), но с 6 ложными тревогами вместо одной
при пороге модели.

Загружайте joblib только из доверенного источника: формат допускает выполнение
кода при десериализации.
