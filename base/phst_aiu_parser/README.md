# Physical Sciences and Technology — AIU Parser

Парсер архива https://phst.kaznu.kz/index.php/journal

Что делает:
1. Находит все выпуски архива.
2. Заходит в статьи.
3. Находит PDF.
4. Извлекает текст PDF.
5. Ищет:
   - Astana International University
   - Астана Халықаралық Университеті
   - AIU
6. Сохраняет контекст найденного совпадения.
7. Создаёт results.xlsx и results.sqlite.

По состоянию на проверку сайта архив содержит выпуски 2014–2026.
Сайт журнала сам указывает Scopus в разделе Indexing & Abstracting, поэтому
в результатах для найденных статей ставится "YES (journal site lists Scopus)".
Это означает индексацию журнала, а не подтверждение, что конкретная статья
индивидуально индексирована в Scopus.

Установка:
    pip install -r requirements.txt

Запуск:
    python main.py

Или Windows:
    run.bat
