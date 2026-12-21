# Как собрать статью

## Просмотр на GitHub

Для быстрого просмотра откройте [article.pdf](article.pdf) в корне репозитория. Это сохранённая копия. Сборка в GitHub Actions создаёт отдельный PDF для каждого запуска и не меняет файлы в ветке.

1. Перейдите в [Actions → Build](https://github.com/limon4ik-black/rail/actions/workflows/build.yml).
2. Откройте успешный запуск для нужного коммита в ветке `main`.
3. В разделе **Artifacts** выберите **article.pdf**. PDF сохраняется без упаковки в ZIP.

[Сценарий сборки](.github/workflows/build.yml) запускается при отправке изменений и создании или обновлении pull request. Его также можно запустить вручную через **Run workflow**. Как и в [шаблоне МИСИС](https://github.com/sadekovlar/misis-article-latex), на Windows проверяются Times New Roman и Courier New, затем Tectonic 0.17.0 собирает статью. Для этого достаточно файлов в корне и каталогов `figures` и `fonts`.

## Локальная сборка

В корне репозитория выполните `make article` с установленным Tectonic. Для первой сборки нужен доступ к пакетам TeX. Готовый файл появится в `build/article.pdf`. То же самое без Make можно сделать двумя командами.

```bash
mkdir -p build
tectonic -o build article.tex
```

Для обновления копии в корне сначала проверьте собранный PDF, затем скопируйте его в `article.pdf` и сохраните изменение в Git. Команда `make clean` убирает только локальные результаты `make article` и `make dist`.

## Overleaf

Выполните `make dist` с установленной утилитой `zip`. Импортируйте `dist/misis-article.zip` через **New Project → Upload Project**. Выберите компилятор **XeLaTeX** и главный документ `article.tex`. В архив включены класс, иллюстрации, запасной шрифт, лицензии и эта инструкция.

## Оформление

Класс оформления взят из [шаблона МИСИС](https://github.com/sadekovlar/misis-article-latex). На компьютере без Times New Roman загружается вложенный Liberation Serif. Для смены нумерации таблиц на римскую достаточно убрать из преамбулы статьи команду `\renewcommand{\thetable}{\arabic{table}}`. Класс менять не нужно.

Имена авторов уже указаны. В четвёртом аргументе двух команд `\misisauthor` можно вписать университетские адреса электронной почты, во втором — подтверждённое название кафедры, если этого потребует преподаватель.

В записях [6] и [7] статьи стоят ссылки на [основной набор](https://github.com/limon4ik-black/rail/tree/main/dataset) и [проект](https://github.com/limon4ik-black/rail). При изменении адресов обновите их в `article.tex` и пересоберите PDF.

Условия распространения класса изложены в `LICENSE-template.txt`, шрифтов — в `fonts/OFL.txt`.
