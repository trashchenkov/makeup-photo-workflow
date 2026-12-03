# Установка на macOS и Linux

Достаточно папки `makeup-photo/` целиком. Запускайте команды из неё — там, где находится `SKILL.md`. Окружение Python хранится отдельно от скилла.

## macOS

Нужны Xcode Command Line Tools (`swiftc`), системный Apple Vision и ImageMagick 7 (`magick`). Дополнительные модели скачивать не надо.

```bash
python3 -m venv "$HOME/.venvs/makeup-photo"
source "$HOME/.venvs/makeup-photo/bin/activate"
python -m pip install Pillow NumPy SciPy
```

## Linux

Инструкция для Debian 12 и Ubuntu 24.04. Проверено на Debian 12 (x86-64 и ARM64) и Ubuntu 24.04 (ARM64). GPU не нужен. HEIC читает `pillow-heif`; отдельный HEIC-плагин для ImageMagick не требуется.

```bash
sudo apt update
sudo apt install python3 python3-venv imagemagick fonts-dejavu-core libgl1 libegl1 libgles2 libglib2.0-0 libportaudio2 ca-certificates
python3 -m venv "$HOME/.venvs/makeup-photo"
source "$HOME/.venvs/makeup-photo/bin/activate"
python -m pip install -r scripts/requirements-linux.txt
python scripts/vision_linux.py setup
```

`setup` скачивает и проверяет три модели MediaPipe. По умолчанию они сохраняются в `~/.cache/makeup-photo/models`; можно задать `MAKEUP_MODELS_DIR`. Сеть нужна для установки, не для обработки. По [документации MediaPipe](https://developers.google.com/edge/mediapipe/solutions/privacy), библиотека может отправлять метрики использования, но не изображения. Чтобы исключить исходящие подключения, запускайте обработку с отключённой сетью.

## После установки

В новом терминале активируйте окружение командой `source "$HOME/.venvs/makeup-photo/bin/activate"`. Дальше используйте команду из [скилла](../SKILL.md). Она одинакова на обеих системах. На Linux маски строит другая модель, поэтому ретушь и отметки на сложных ракурсах могут отличаться от macOS.
