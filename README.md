# Dосстановление изображений при сочетании шума и размытия

### Запуск

Из папки `neurocomputers_research` (рекомендуется Python 3.13.5 — версия эксперимента):

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/prepare_data.py --download
jupyter lab main.ipynb
```

BSDS500 скачивается отдельно и извлекается в `data/BSDS500`. Результаты повторного запуска сохраняются в `reproduced_results/`.

### Файлы

- `main.ipynb` — основной ход исследования и эксперименты
- `scripts/` — подготовка данных, функции восстановления, дополнительные расчёты и визуализации
- `results/01_csv/` — таблицы с исходными результатами и метриками
- `results/02_images/` — графики и примеры восстановленных изображений
- `results/03_other/` — веса моделей, параметры и протоколы эксперимента
- `requirements.txt` — зависимости
