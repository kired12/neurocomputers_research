from original_functions import *
Path('reproduced_results/extension').mkdir(parents=True, exist_ok=True)
rows=[]
for j,(image_id,image) in enumerate(val_images,1):
    for scenario,kernel in kernels.items():
        _,damaged,_=degrade(image,kernel,NOISE_SIGMA,image_seed(image_id))
        for method,grid in [('Гаусс',GAUSSIAN_GRID),('Винер',WIENER_GRID)]:
            for parameter in grid:
                arr=restore_gaussian(damaged,parameter) if method=='Гаусс' else restore_wiener(damaged,kernel,parameter)
                p,s=metrics(image,arr); rows.append(dict(image_id=image_id,scenario=scenario,method=method,parameter=parameter,psnr_db=p,ssim=s))
    if j%4==0:print('grid',j,flush=True)
a=pd.DataFrame(rows);b=pd.read_csv(reference_file('validation_grid.csv'),dtype={'image_id':str});keys=['image_id','scenario','method','parameter'];a=a.sort_values(keys).reset_index(drop=True);b=b.sort_values(keys).reset_index(drop=True);assert a[keys].equals(b[keys]);diff=(a[['psnr_db','ssim']]-b[['psnr_db','ssim']]).abs().max();a.to_csv('reproduced_results/extension/validation_grid_recomputed.csv',index=False); print('max differences',diff.to_dict(),flush=True)
assert diff.max()<1e-8
