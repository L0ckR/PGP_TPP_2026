# ПГП / ТПП · 2026

Материалы для Ибрагимова Далгата Магомедалиевича, группа М8О-408Б-23. Варианты лабораторных и курсовой сверены с ведомостью 3 декабря 2026 года, варианты домашних заданий — 9 декабря. Комплект подготовлен с помощью Codex для изучения, воспроизведения экспериментов и подготовки к защите.

| Работа | Вариант и задача | Исходники и данные | Отчёт |
|---|---|---|---|
| ЛР 1 | 1 · Сложение векторов double | [labs/01](labs/01) | [PDF](reports/lab-01.pdf) · [DOCX](reports/lab-01.docx) |
| ЛР 2 | 4 · Уменьшение изображения методом SSAA | [labs/02](labs/02) | [PDF](reports/lab-02.pdf) · [DOCX](reports/lab-02.docx) |
| ЛР 3 | 3 · Классификация по минимальному расстоянию | [labs/03](labs/03) | [PDF](reports/lab-03.pdf) · [DOCX](reports/lab-03.docx) |
| ЛР 4 | 2 · Обращение матрицы | [labs/04](labs/04) | [PDF](reports/lab-04.pdf) · [DOCX](reports/lab-04.docx) |
| ЛР 5 | 5 · Блочная сортировка чёт-нечет и битоническое слияние | [labs/05](labs/05) | [PDF](reports/lab-05.pdf) · [DOCX](reports/lab-05.docx) |
| ЛР 6 | 1 · Заряженные частицы, CUDA и OpenGL | [labs/06](labs/06) | [PDF](reports/lab-06.pdf) · [DOCX](reports/lab-06.docx) |
| КР | 9 · Трассировка лучей для гексаэдра, додекаэдра и икосаэдра | [coursework](coursework) | [PDF](reports/coursework.pdf) · [DOCX](reports/coursework.docx) |

[Видео курсовой в Google Drive](https://drive.google.com/file/d/1a6J70E4qywYcWqJMfzjTOfmBYDM6yH4n/view?usp=drivesdk) · [Исходный MP4](coursework/media/orbit.mp4) · [Кадр в полном разрешении](coursework/media/orbit-preview.png). Полный облёт занимает 10 секунд при 2560 × 1440 и 60 кадрах/с. Для эксперимента из отчёта сохранены [10 исходных ракурсов](coursework/media/frames.jpg) и [замеры](coursework/benchmarks.csv).

[Условия, шаблоны, примеры и вопросы к защите](references/README.md) взяты из материалов преподавателя. Файлы CSV рядом с решениями содержат измеренные времена. Локальные тесты и замеры выполнены на RTX 4070 Ti SUPER под WSL 2. Сервер курса использует GTX 1650.

## Домашние задания

| Работа и вариант | Задание | Исходник | Тема письма |
|---|---|---|---|
| ДЗ 1 · вариант 1 | [Корни квадратного уравнения](references/hw1.pdf) | [main.c](homework/01/main.c) | `pgp:hw1` |
| ДЗ 2 · вариант 1 | [Пузырьковая сортировка массива float](references/hw2.pdf) | [main.c](homework/02/main.c) | `pgp:hw2` |

Сборка и проверка примеров и граничных случаев из корня репозитория:

```bash
mkdir -p build
gcc -std=c17 -O2 -Wall -Wextra -Werror homework/01/main.c -lm -o build/hw1
gcc -std=c17 -O2 -Wall -Wextra -Werror homework/02/main.c -lm -o build/hw2
python3 homework/verify.py build/hw1 build/hw2
```

## Сборка и запуск

Из корня репозитория можно проверить первую лабораторную так:

```bash
mkdir -p build
nvcc -O2 -Werror cross-execution-space-call labs/01/main.cu -o build/lab1
build/lab1 < labs/01/sample.in
cat labs/01/expected.txt
```

ЛР 2 и 3 собираются той же командой с соответствующим номером. Запускайте примеры из каталога работы, чтобы относительные пути в `sample.in` указывали на бинарные изображения. Для ЛР 4 и 5 команда `make -C labs/04 test` или `make -C labs/05 test` собирает обе реализации и запускает проверку. Для ЛР 6 нужны FreeGLUT и OpenGL. Управление и проверка без окна описаны в [инструкции](labs/06/README.md).

В каталоге [курсовой](coursework) команда `make` собирает программу. Выведите сцену командой `./coursework --default`, затем запустите `./coursework --gpu < scene.txt` или `./coursework --cpu < scene.txt`. Исходная сцена записывает кадры в текущий каталог. Путь вывода задаёт вторая строка конфигурации.

## Отчёты и подпись

Текстовые источники отчётов находятся в `report.md` каждой работы. Для пересборки нужны Python с пакетами `python-docx markdown-it-py pillow` и LibreOffice:

```bash
python tools/make_reports.py
libreoffice --headless --convert-to pdf --outdir reports reports/*.docx
```

Проверяющая система принимает исходник одной лабораторной или архив многофайловой программы и отдельную подпись ASCII. Официальные требования к авторству, электронной подписи и отправке приведены в [памятке курса](<references/Общая информация.pdf>). Для программы, которую вы сдаёте от своего имени, используйте свой существующий ключ. Пример для ЛР 1:

```bash
gpg --list-secret-keys --keyid-format long
gpg --local-user KEY_ID --armor --detach-sign labs/01/main.cu
gpg --verify labs/01/main.cu.asc labs/01/main.cu
```

Вместо `KEY_ID` укажите идентификатор своего ключа. Аналогичные команды применяются к PDF или [архиву курсовой](submission/coursework.tar). Пересобрать архив после изменений можно из корня:

```bash
tar -cf submission/coursework.tar coursework/{makefile,tracing.cu,floor.data,scene.txt}
```
