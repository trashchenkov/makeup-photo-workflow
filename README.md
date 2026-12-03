# Портреты визажиста — скиллы и локальная обработка

Рабочий процесс для портретов с макияжем: выровнять кожу и сохранить фактуру, подобрать цвет и убрать конкретные отвлекающие детали. Это не генератор портретов: код не меняет форму лица или тела и не публикует фото.

- [Весь процесс](.codex/skills/makeup-photo-workflow/SKILL.md) — как читать скринкасты, выбирать этап и сравнивать результаты.
- [Кожа](.codex/skills/makeup-photo-skin/SKILL.md) — текстура, выравнивание и сияние без вмешательства в макияж.
- [Цвет](.codex/skills/makeup-photo-color/SKILL.md) — выбор и проверка стиля по паре портретных экспортов.
- [Финиш](.codex/skills/makeup-photo-finish/SKILL.md) — локальное сглаживание, тон шеи и декольте, чистка фона.

В репозитории **нет фотографий, скринкастов, коллажей, персональных масок и цветовых таблиц конкретной съёмки**. Для работы используйте собственные материалы локально.

## Быстрый старт

```bash
git clone https://github.com/trashchenkov/makeup-photo-workflow.git
cd makeup-photo-workflow
python3 -m venv .venv
source .venv/bin/activate
python -m pip install Pillow NumPy SciPy
python автообработка/портрет.py --help
```

Нужны macOS, Xcode Command Line Tools для `swiftc` и ImageMagick 7 (`magick`). Ориентиры лица находятся на устройстве через Apple Vision. Положите входные файлы в локальную папку `photos/`; папки `photos/`, `output/` и `recipes/` игнорируются Git.

```bash
# Проба до цветокоррекции
python автообработка/портрет.py photos/original.jpg output/skin

# Сравнение уже обработанных версий, без новой ретуши
python автообработка/портрет.py photos/after-lightroom.jpg output/compare \
  --start lightroom --original photos/original.jpg --reference photos/final.jpg
```

Скрипт сохраняет этапы отдельными полноразмерными JPEG, создаёт коллаж в один ряд и пишет `отчёт.json`. [Другие команды, форматы настроек и ограничения](автообработка/README.md).
