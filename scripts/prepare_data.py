"""Извлекает только официальные JPEG, без распаковки произвольных путей."""
import argparse
from pathlib import Path
import tarfile
from urllib.request import urlretrieve
import re

URL = 'https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz'
ROOT = Path(__file__).resolve().parent.parent
COUNTS = {'train': 200, 'val': 100, 'test': 200}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, default=ROOT / 'BSR_bsds500.tgz')
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    if not args.archive.is_file() and args.download:
        temp = args.archive.with_suffix('.part')
        urlretrieve(URL, temp)
        temp.replace(args.archive)
    if not args.archive.is_file():
        raise FileNotFoundError(f'Скачайте архив по адресу {URL} и укажите --archive')
    target = ROOT / 'data' / 'BSDS500'
    with tarfile.open(args.archive, 'r:*') as archive:
        selected = {}
        for member in archive:
            match = re.search(r'(?:^|/)BSDS500/data/images/(train|val|test)/(\d+\.jpg)$', member.name)
            if match and member.isfile():
                split, name = match.groups()
                if (split, name) in selected:
                    raise ValueError(f'Повтор в архиве: {split}/{name}')
                selected[split, name] = member
        for split, expected in COUNTS.items():
            count = sum(s == split for s, _ in selected)
            if count != expected:
                raise ValueError(f'{split}: найдено {count}, ожидалось {expected}')
        for (split, name), member in selected.items():
            path = target / split / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as stream:
                path.write_bytes(stream.read())
    print('Извлечено:', COUNTS, 'в', target)

if __name__ == '__main__':
    main()
