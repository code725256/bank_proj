# Тестовые сценарии переводов

Три CSV в `ml/data/scenarios/` проверяют обычные переводы, законные выбросы и организованную серию переводов. Все идентификаторы и метаданные переводов синтетические. Генератор использует `random_state=42` (отдельный воспроизводимый поток для каждого сценария).

## Источник и формат

Исходный проект использует `creditcard.csv` со столбцами `Time`, `V1`–`V28`, `Amount`, `Class`. Скрипт ищет его в `base/creditcard.csv` или `ml/test/data/raw/creditcard.csv`; также можно передать `--source`. Исходный CSV только читается. Из первых 20 000 корректных строк с `Class=0` берутся средние и ковариация анонимных признаков. `V1`–`V28` в сценариях генерируются из многомерного нормального распределения с этими параметрами. Это синтетические модельные признаки, а не реальные транзакции или восстановленные признаки конкретных переводов. Такая статистическая имитация годится только для демонстрации интеграции; её оценка моделью не является достоверной оценкой риска банковского перевода.

Каждый сценарий содержит 100 строк. Помимо исходных числовых признаков есть `transaction_id`, `client_id`, `sender_account`, `recipient_account`, `timestamp` (UTC), `amount`, `transaction_type`, `device_id`, `city`, `is_new_recipient`, `is_new_device`, `scenario`, `ground_truth`, `is_legal_outlier`, `is_coordinated_pattern`, `sequence_id`. `Class=0` у всех строк: `SUSPICIOUS_PATTERN` обозначает подозрительный паттерн, а не доказанное мошенничество. В модель передаются строго `Time`, `V1`–`V28`, `Amount`; метки и текстовые поля исключены.

## Запуск из корня репозитория в PowerShell

Установите зависимости из `ml/test/requirements.txt` и положите исходный `creditcard.csv` в один из указанных путей. Затем:

```powershell
python ml/ml/src/generate_scenarios.py
python ml/test/src/train.py
python ml/ml/src/test_scenarios.py --scenario 1
python ml/ml/src/test_scenarios.py --scenario 2
python ml/ml/src/test_scenarios.py --scenario 3
python ml/ml/src/test_scenarios.py --all
python -m unittest discover -s ml/ml/tests -v
python -m unittest discover -s ml/test/tests -v
```

Если CSV находится в другом месте, используйте `--source 'C:\путь\creditcard.csv'` у генератора и `train.py`. У старого `predict.py` также есть необязательный `--source`; старые вызовы без него работают как прежде, когда CSV лежит в `ml/test/data/raw/`.

`test_scenarios.py` берёт модель из `ml/test/models/` (туда сохраняет `ml/test/src/train.py`). Если модели нет, выводит `model_probability=N/A` и считает только поведенческий риск; обучите модель командой `python ml/test/src/train.py --source base/creditcard.csv`. Модельные файлы не добавляются в Git.

## Интерпретация

Для каждой строки показаны ground truth, `model_probability`, `behavior_risk`, `final_risk_score` и решение. Поведенческий анализатор считает скорость, сумму за 5/30 минут, повторение получателя, отклонение от среднего клиента и время с последнего перевода. Финальный балл складывает `existing_model_risk` (не более 20), `behavior_risk`, `velocity_risk` и `recipient_concentration_risk`. `LOW` = 0–30, `MEDIUM` = 31–70, `HIGH` = 71–100. `REVIEW REQUIRED` и `SUSPICIOUS - REVIEW` требуют проверки и не означают доказанное мошенничество. Сценарий 2 измеряет ложные `HIGH` по законным операциям.

Старая модель оценивает отдельные строки и обучена на анонимном датасете кредитных карт, а не на переводах. По `Time`, `Amount`, `V1`–`V28` нельзя восстановить нового получателя, устройство, скорость или связи счетов. Для реальной интеграции нужны схема и реальные (обезличенные) исторические переводы, корректная разметка и отдельная проверка качества, особенно калибровки вероятности.
