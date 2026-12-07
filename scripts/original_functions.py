from pathlib import Path
import hashlib
import json
import platform
import sys
import importlib.metadata as metadata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import convolve, gaussian_filter
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.restoration import wiener
from IPython.display import display
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Фиксируем настройки эксперимента
SEED = 42
DATA_DIR = Path('data/BSDS500')
REFERENCE_RESULTS = Path('results')  # исходные измерения
def reference_file(filename):
    filename = Path(filename)
    folder = '01_csv' if filename.suffix == '.csv' else ('02_images' if filename.suffix == '.png' else '03_other')
    return REFERENCE_RESULTS / folder / filename

NOISE_SIGMA = 0.05
BLUR_SIGMA = 2.0
GAUSSIAN_SIZE = 13
MOTION_LENGTH = 9
TEST_SIZE = 80
VAL_SIZE = 24
PAD = 16
GAUSSIAN_GRID = [0.4, 0.6, 0.8, 1.0, 1.2, 1.6, 2.0]
WIENER_GRID = [0.003, 0.01, 0.03, 0.1, 0.2, 0.3, 0.6, 1.0, 3.0]
PATCH_SIZE = 64
PATCHES_PER_IMAGE = 2
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 0.001
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
elif torch.backends.mps.is_available():
    DEVICE = torch.device('mps')
else:
    DEVICE = torch.device('cpu')
    torch.set_num_threads(min(4, torch.get_num_threads()))
versions = {name: metadata.version(name) for name in ['numpy', 'scipy', 'scikit-image', 'pandas', 'matplotlib', 'Pillow', 'torch']}
# True — заново подобрать параметры и обучить CNN; False — использовать приложенные результаты настройки.
REBUILD_TRAINING = False
if not REBUILD_TRAINING:
    DEVICE = torch.device("cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))

print('Устройство для обучения и предварительной оценки:', DEVICE)
print(versions)

if not REBUILD_TRAINING:
    saved_config = json.loads((reference_file('config.json')).read_text(encoding='utf-8'))
    saved_manifest = pd.read_csv(reference_file('manifest.csv'), dtype={'image_id': str})
    for key, value in {'seed': SEED, 'noise_sigma': NOISE_SIGMA, 'blur_sigma': BLUR_SIGMA,
                       'gaussian_size': GAUSSIAN_SIZE, 'motion_length': MOTION_LENGTH, 'pad': PAD,
                       'validation_size': VAL_SIZE, 'test_size': TEST_SIZE, 'gaussian_grid': GAUSSIAN_GRID,
                       'wiener_grid': WIENER_GRID, 'patch_size': PATCH_SIZE, 'patches_per_image': PATCHES_PER_IMAGE,
                       'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'learning_rate': LEARNING_RATE}.items():
        assert saved_config[key] == value, f'Несовпадение параметра {key}; требуется переобучение'
    assert hashlib.sha256((reference_file('cnn_weights.pt')).read_bytes()).hexdigest() == saved_config['weights_sha256']

    reference_protocol = json.loads((reference_file('test_protocol.json')).read_text(encoding='utf-8'))
    for filename, key in [('validation_grid.csv', 'validation_grid_sha256'), ('training_history.csv', 'training_history_sha256'), ('manifest.csv', 'manifest_sha256')]:
        assert hashlib.sha256((reference_file(filename)).read_bytes()).hexdigest() == reference_protocol[key], f'Изменен исходный файл {filename}'
    assert reference_protocol['weights_sha256'] == saved_config['weights_sha256']


def read_image(path):
    with Image.open(path) as img:
        return np.asarray(img.convert('RGB'), dtype=np.float32) / 255.0


def choose_indices(n, count, seed):
    return sorted(np.random.default_rng(seed).choice(n, count, replace=False).tolist())


rows = []
for split, expected in {'train': 200, 'val': 100, 'test': 200}.items():
    paths = sorted((DATA_DIR / split).glob('*.jpg'))
    assert len(paths) == expected, f'{split}: найдено {len(paths)}, ожидалось {expected}'
    count = {'train': 200, 'val': VAL_SIZE, 'test': TEST_SIZE}[split]
    selected = set(choose_indices(len(paths), count, SEED + (split == 'val')))
    for i, path in enumerate(paths):
        image = read_image(path)
        assert image.shape in [(321, 481, 3), (481, 321, 3)]
        rows.append({'split': split, 'image_id': path.stem, 'file': path.relative_to(DATA_DIR).as_posix(),
                     'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'selected': i in selected})
manifest = pd.DataFrame(rows)
assert manifest.image_id.is_unique and manifest.sha256.is_unique
assert manifest.groupby('split').selected.sum().to_dict() == {'train': 200, 'val': VAL_SIZE, 'test': TEST_SIZE}
if not REBUILD_TRAINING:
    pd.testing.assert_frame_equal(manifest, saved_manifest)
display(manifest.groupby('split').selected.agg(['count', 'sum']))
train_rows = manifest.query("split == 'train' and selected")
val_rows = manifest.query("split == 'val' and selected")
val_images = [(r.image_id, read_image(DATA_DIR / r.file)) for r in val_rows.itertuples()]

def gaussian_kernel(size, sigma):
    if size % 2 != 1 or sigma <= 0:
        raise ValueError('Нужны нечётный размер и положительная sigma')
    coords = np.arange(size) - size // 2
    xx, yy = np.meshgrid(coords, coords)
    kernel = np.exp(-(xx**2 + yy**2)/(2*sigma**2))
    return (kernel/kernel.sum()).astype(np.float32)


def motion_kernel(length):
    if length % 2 != 1 or length < 1:
        raise ValueError('Длина должна быть положительной и нечётной')
    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[length//2, :] = 1/length
    return kernel


def blur_image(image, kernel):
    # третья размерность ядра = 1, цвета не смешиваются
    return convolve(image, kernel[:, :, None], mode='reflect')


def degrade(image, kernel, noise_sigma, seed):
    blurred = blur_image(image, kernel)
    noise = np.random.default_rng(seed).standard_normal(image.shape, dtype=np.float32) * noise_sigma
    raw = blurred + noise
    damaged = np.clip(raw, 0, 1).astype(np.float32)
    clipped = np.mean((raw < 0) | (raw > 1))
    return blurred, damaged, float(clipped)


def image_seed(image_id):
    # стабильно между запусками Python, в отличие от встроенного hash()
    return int.from_bytes(hashlib.sha256(f'{SEED}:{image_id}'.encode()).digest()[:8], 'little')


kernels = {'A: Gaussian': gaussian_kernel(GAUSSIAN_SIZE, BLUR_SIGMA),
           'B: Motion': motion_kernel(MOTION_LENGTH)}

scenario_labels = {'A: Gaussian': 'A: гауссово размытие', 'B: Motion': 'B: смаз движения'}
method_colors = {'Вход': 'tab:blue', 'Гаусс': 'tab:orange', 'Винер': 'tab:green', 'CNN': 'tab:red'}



def metrics(original, restored):
    if original.shape != restored.shape or original.ndim != 3 or original.shape[2] != 3:
        raise ValueError('Изображения должны иметь одинаковую форму H×W×3')
    for arr in (original, restored):
        if not np.isfinite(arr).all() or arr.min() < 0 or arr.max() > 1:
            raise ValueError('Ожидаются конечные значения от 0 до 1')
    if np.array_equal(original, restored):
        return float('inf'), 1.0
    psnr = peak_signal_noise_ratio(original, restored, data_range=1.0)
    ssim = structural_similarity(original, restored, channel_axis=-1, data_range=1.0,
                                 gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
    return float(psnr), float(ssim)

def restore_gaussian(damaged, sigma):
    restored = gaussian_filter(damaged, sigma=(sigma, sigma, 0), mode='reflect')
    return np.clip(restored, 0, 1).astype(np.float32)


def restore_wiener(damaged, kernel, balance):
    padded = np.pad(damaged, ((PAD, PAD), (PAD, PAD), (0, 0)), mode='symmetric')
    restored = np.stack([wiener(padded[:, :, c], kernel, balance=balance, clip=False)
                         for c in range(3)], axis=-1)
    restored = restored[PAD:-PAD, PAD:-PAD, :]
    return np.clip(restored, 0, 1).astype(np.float32)

if REBUILD_TRAINING:
    rows = []
    for image_id, image in val_images:
        for scenario, kernel in kernels.items():
            _, damaged, _ = degrade(image, kernel, NOISE_SIGMA, image_seed(image_id))
            for method, grid in [('Гаусс', GAUSSIAN_GRID), ('Винер', WIENER_GRID)]:
                for parameter in grid:
                    restored = (restore_gaussian(damaged, parameter) if method == 'Гаусс'
                                else restore_wiener(damaged, kernel, parameter))
                    psnr, ssim = metrics(image, restored)
                    rows.append({'image_id': image_id, 'scenario': scenario, 'method': method,
                                 'parameter': parameter, 'psnr_db': psnr, 'ssim': ssim})
    tuning = pd.DataFrame(rows)
    assert len(tuning) == VAL_SIZE * 2 * (len(GAUSSIAN_GRID) + len(WIENER_GRID))
    assert not tuning.duplicated(['image_id', 'scenario', 'method', 'parameter']).any()
    assert np.isfinite(tuning[['psnr_db', 'ssim']]).all().all()

else:
    tuning = pd.read_csv(reference_file("validation_grid.csv"), dtype={"image_id": str})
    assert len(tuning) == VAL_SIZE * 2 * (len(GAUSSIAN_GRID) + len(WIENER_GRID))
    assert not tuning.duplicated(["image_id", "scenario", "method", "parameter"]).any()
    assert set(tuning.image_id) == set(val_rows.image_id)
    assert np.isfinite(tuning[["psnr_db", "ssim"]]).all().all()
means = tuning.groupby(['scenario', 'method', 'parameter'], as_index=False)[['psnr_db', 'ssim']].mean()
selected = means.sort_values(['psnr_db', 'ssim', 'parameter'], ascending=[False, False, True]).groupby(['scenario', 'method'], as_index=False).head(1).sort_values(['scenario', 'method'])
parameters = {(r.scenario, r.method): r.parameter for r in selected.itertuples()}
display(selected.round(4))

class RestorationCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [nn.Conv2d(3, 16, 3, padding=1, padding_mode='reflect'), nn.ReLU()]
        for _ in range(4):
            layers.extend([nn.Conv2d(16, 16, 3, padding=1, padding_mode='reflect'), nn.ReLU()])
        layers.append(nn.Conv2d(16, 3, 3, padding=1, padding_mode='reflect'))
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return x + self.net(x)




def make_patches(images, seed):
    rng = np.random.default_rng(seed)
    inputs, targets = [], []
    margin = 6  # радиус гауссова ядра 13×13
    side = PATCH_SIZE + 2 * margin
    for _, image in images:
        height, width = image.shape[:2]
        for i in range(PATCHES_PER_IMAGE):
            kernel = list(kernels.values())[i % len(kernels)]
            y = int(rng.integers(0, height - side + 1))
            x = int(rng.integers(0, width - side + 1))
            patch = image[y:y+side, x:x+side]
            _, damaged, _ = degrade(patch, kernel, NOISE_SIGMA, int(rng.integers(0, 2**32)))
            inputs.append(damaged[margin:-margin, margin:-margin])
            targets.append(patch[margin:-margin, margin:-margin])
    # PyTorch использует форму N×C×H×W, а NumPy-изображения — H×W×C
    x = torch.from_numpy(np.stack(inputs)).permute(0, 3, 1, 2).contiguous()
    y = torch.from_numpy(np.stack(targets)).permute(0, 3, 1, 2).contiguous()
    return TensorDataset(x, y)


def central_mse(prediction, target):
    return nn.functional.mse_loss(prediction[:, :, 6:-6, 6:-6], target[:, :, 6:-6, 6:-6])




def restore_cnn(damaged):
    model.eval()
    x = torch.from_numpy(damaged).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        result = model(x).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    return result


def restore_methods(damaged, scenario, kernel):
    return {'Вход': damaged,
            'Гаусс': restore_gaussian(damaged, parameters[scenario, 'Гаусс']),
            'Винер': restore_wiener(damaged, kernel, parameters[scenario, 'Винер']),
            'CNN': restore_cnn(damaged)}




