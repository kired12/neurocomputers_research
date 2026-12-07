from original_functions import *


def selected_parameters(grid):
    means = grid.groupby(['scenario', 'method', 'parameter'], as_index=False)[['psnr_db', 'ssim']].mean()
    return (
        means.sort_values(['psnr_db', 'ssim', 'parameter'], ascending=[False, False, True])
        .groupby(['scenario', 'method'], as_index=False)
        .head(1)
        .sort_values(['scenario', 'method'])[['scenario', 'method', 'parameter']]
        .reset_index(drop=True)
    )


out = Path('reproduced_results/extension')
out.mkdir(parents=True, exist_ok=True)
grids = {'Гаусс': GAUSSIAN_GRID, 'Винер': WIENER_GRID}
keys = ['image_id', 'scenario', 'method', 'parameter']
metric_columns = ['psnr_db', 'ssim']
rows = []
for j, (image_id, image) in enumerate(val_images, 1):
    for scenario, kernel in kernels.items():
        _, damaged, _ = degrade(image, kernel, NOISE_SIGMA, image_seed(image_id))
        for method, grid in grids.items():
            for parameter in grid:
                restored = (restore_gaussian(damaged, parameter) if method == 'Гаусс'
                            else restore_wiener(damaged, kernel, parameter))
                psnr, ssim = metrics(image, restored)
                rows.append(dict(image_id=image_id, scenario=scenario, method=method,
                                 parameter=parameter, psnr_db=psnr, ssim=ssim))
    if j % 4 == 0:
        print('grid', j, flush=True)

computed = pd.DataFrame(rows, columns=keys + metric_columns).sort_values(keys).reset_index(drop=True)
reference = pd.read_csv(reference_file('validation_grid.csv'), dtype={'image_id': str})
reference = reference.sort_values(keys).reset_index(drop=True)
expected_keys = pd.MultiIndex.from_tuples([
    (image_id, scenario, method, parameter)
    for image_id in val_rows.image_id
    for scenario in kernels
    for method, grid in grids.items()
    for parameter in grid
], names=keys).sort_values()

for label, frame in [('Пересчёт', computed), ('Эталон', reference)]:
    actual_keys = pd.MultiIndex.from_frame(frame[keys])
    if not actual_keys.equals(expected_keys):
        raise ValueError(f'{label}: неполная сетка, лишние или повторяющиеся ключи')
    if not np.isfinite(frame[metric_columns].to_numpy()).all():
        raise ValueError(f'{label}: сетка содержит неконечные метрики')

pd.testing.assert_frame_equal(computed[keys], reference[keys], check_exact=True)
pd.testing.assert_frame_equal(selected_parameters(computed), selected_parameters(reference), check_exact=True)
diff = (computed[metric_columns] - reference[metric_columns]).abs().max()
computed.to_csv(out / 'validation_grid_recomputed.csv', index=False)
print('max differences', diff.to_dict(), flush=True)

# Пороги сверки из основного ноутбука учитывают шкалы метрик и численные различия CPU.
tolerances = {'psnr_db': 0.001, 'ssim': 0.0001}
for metric, tolerance in tolerances.items():
    if diff[metric] > tolerance:
        raise ValueError(f'{metric}: максимальное отклонение {diff[metric]:.6g} превышает допуск {tolerance:g}')
