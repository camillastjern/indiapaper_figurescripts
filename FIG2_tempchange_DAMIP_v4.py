

import glob
import fnmatch
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors       
import cartopy.feature as cfeature                                                                                                    
plt.switch_backend('agg')
from matplotlib.cm import get_cmap
import cartopy.crs as ccrs                                                                                                                                                                                                                            
from matplotlib.colors import ListedColormap                                                                                                  
import cartopy as cart     
from cartopy.util import add_cyclic_point
from func_get_var import func_get_var
from scipy import interpolate
import scipy.stats as stats
from mpl_toolkits.basemap import Basemap, shiftgrid
from scipy.stats import ttest_ind
#import scipy.stats as stats


doread=0
dotrends=0
doSH=0

chosenvar='tas'

experiments=['historical','hist-GHG','hist-aer']
nexp=len(experiments)

year_datastart=1850
year_start=1975
year_end=2014
nyears=40 #max no of years is 1975-2020
years=np.linspace(1975,2020,nyears)

#regions=['GLB','50-70N-LND','30-50N-LND','10-30N-LND','IND-LND']
regions=['GLB-LND','50-70N-LND','30-50N-LND','10-30N-LND','IND-LND']
if doSH: regions=['GLB-LND','50-70S-LND','30-50S-LND','10-30S-LND','IND-LND']

print(regions)
#regions=['GLB','IND-LND','10-30N-LND','30-50N-LND','50-70N-LND']
nregions=len(regions)


#Load observed temeratures
obstrends=np.empty((nregions,4))
for r in range(0,nregions):
    obstrends[r,:]=np.load('warmingtrend_4obs_1975-2014_'+regions[r]+'.npy')


#models=['CAMS-CSM1-0','CAS-ESM2-0','MIROC-ES2H','CanESM5-1','ACCESS-CM2','ACCESS-ESM1-5','AWI-CM-1-1-MR','AWI-ESM-1-1-LR','BCC-CSM2-MR','BCC-ESM1','CESM2-FV2','CESM2-WACCM-FV2','CESM2-WACCM','CESM2','CIESM','CMCC-CM2-HR4','CMCC-CM2-SR5','CMCC-ESM2','CNRM-CM6-1-HR','CNRM-CM6-1','CNRM-ESM2-1','CanESM5-CanOE','CanESM5','E3SM-1-0','E3SM-1-1-ECA','E3SM-1-1','EC-Earth3-AerChem','EC-Earth3-CC','EC-Earth3-Veg','EC-Earth3','FGOALS-f3-L','FIO-ESM-2-0','GFDL-CM4','GFDL-ESM4','GISS-E2-1-G-CC','GISS-E2-1-G','GISS-E2-1-H','GISS-E2-2-H','HadGEM3-GC31-LL','HadGEM3-GC31-MM','ICON-ESM-LR','IITM-ESM','INM-CM4-8','INM-CM5-0','IPSL-CM5A2-INCA','IPSL-CM6A-LR','KACE-1-0-G','KIOST-ESM','MCM-UA-1-0','MIROC-ES2L','MIROC6','MPI-ESM-1-2-HAM','MPI-ESM1-2-HR','MPI-ESM1-2-LR','MRI-ESM2-0','NESM3','NorCPM1','NorESM2-LM','NorESM2-MM','SAM0-UNICON','TaiESM1','UKESM1-0-LL','GISS-E2-1-G','GISS-E2-1-H','GISS-E2-2-G','EC-Earth3-Veg-LR','GISS-E2-1-G','UKESM1-1-LL','NorESM2-LM']
#models = list(set(models))
models=['ACCESS-CM2','ACCESS-ESM1-5','BCC-CSM2-MR','CNRM-CM6-1','CanESM5','FGOALS-g3','GFDL-ESM4','GISS-E2-1-G','HadGEM3-GC31-LL','IPSL-CM6A-LR','MIROC6','MRI-ESM2-0','NorESM2-LM']
allmodels=models
nmodels=len(models)

#LANDFRAC
LFfile='/uio/kant/div-cicero-u1/camillwj/TOOLS/USEFULFILES/landfrac_1x1.nc'
landfrac = np.squeeze(func_get_var(LFfile,'landfrac'))
landmask = np.where(landfrac >= 0.25, 1, np.nan)
#landfrac[landfrac<0.25]=np.nan
lat_values = func_get_var(LFfile,'lat')
lon_values = func_get_var(LFfile,'lon')
nlon=len(lon_values)
nlat=len(lat_values)
latr = np.deg2rad(lat_values)
weights = np.cos(latr)
X,Y=np.meshgrid(lon_values,lat_values)

if doread:
    nensmax=3
    #alldata=np.empty((nexp,nmodels,nensmax,nregions,nyears))
    #alldata[:]=np.nan
    #alldata_matrix=np.empty((nexp,nmodels,nensmax,nyears,nlat,nlon))
    #alldata_matrix[:]=np.nan

    alldata = np.full((nexp, nmodels, nensmax, nregions, nyears), np.nan, dtype=np.float64)
    alldata_matrix = np.full((nexp, nmodels, nensmax, nyears, nlat, nlon), np.nan, dtype=np.float32)

    for ex in range(0,nexp):
        datadir='/div/no-backup-nac/CMIP6/CMIP6_downloads/'+experiments[ex]+'/'+chosenvar+'/'
        all_files = glob.glob(os.path.join(datadir, '*')) 

        for m in range(0,nmodels):  
            filestring=datadir+'*_Amon_'+models[m]+'_*_185001-20*12.nc'

            # Filter files using fnmatch with case insensitivity, as some models have experiment region names in capitol letters
            matches = [file for file in all_files if fnmatch.fnmatchcase(file.lower(), filestring.lower())]
            matches = sorted(matches, key=lambda x: int(__import__('re').search(r'r(\d+)', x).group(1))) #sort matches so that r1, r2, r3 come first

            nensmax=3
            if len(matches)>0:
                print('    At least 1 ens. members available for '+models[m]+', '+experiments[ex]+': start processing max '+str(nensmax)+' members..')
                if len(matches)<nensmax: nensmax=len(matches)
                for en in range(0,nensmax):                
                    thefile=matches[en]
                    print('        ..processing ens. member no. '+str(en)+', file name '+thefile)

                    indata = func_get_var(thefile,chosenvar)[:]
                    indata[indata>1000]=np.nan
                    indata[indata<-1000]=np.nan

                    #make annual means instead of monthly means
                    nallyearsM = indata.shape[0] // 12
                    data_am = indata[:nallyearsM*12].reshape(nallyearsM, 12, *indata.shape[1:]).mean(axis=1)

                    #pick out my wanted time period: from 1975 onwards
                    i0 = year_start - year_datastart
                    data = data_am[i0:]

                    getlatlon=1
                    if getlatlon==1:
                        #get lat and lon from the first file I open for each model:
                        lat_valuesM = func_get_var(thefile,'lat')
                        lon_valuesM = func_get_var(thefile,'lon')
                        nlonM=len(lon_valuesM)
                        nlatM=len(lat_valuesM)
                        XM,YM=np.meshgrid(lon_valuesM,lat_valuesM) #individual model grid
                    getlatlon=0

                    #----------Debugging section
                    # After data = data_am[i0:]   (so data is time x lat x lon on model grid)
                    print(f"\n            MODEL {models[m]} EXP {experiments[ex]} ENSEMBLE {en} : data shape {data.shape}")
                    print("              input min/max (raw):", np.nanmin(data), np.nanmax(data))
                    if np.nanmin(data) < 100 or np.nanmax(data) > 400:   # very crude check
                        print("  >>> suspicious absolute values (check units)")

                    # check model grid coords
                    #print("              model lon min/max:", np.min(lon_valuesM), np.max(lon_valuesM))
                    #print("              model lat min/max:", np.min(lat_valuesM), np.max(lat_valuesM))
                    # check target grid coords (landfrac)
                    #print("              landfrac lon min/max:", np.min(lon_values), np.max(lon_values))
                    #print("              landfrac lat min/max:", np.min(lat_values), np.max(lat_values))
                    # check ascending/descending
                    print("              model lat ascending?:", np.all(np.diff(lat_valuesM) > 0))
                    #print("              landfrac lat ascending?:", np.all(np.diff(lat_values) > 0))                    

                    nt = data.shape[0]
                    points = np.column_stack((XM.ravel(), YM.ravel())) # Flatten source coordinates once                
                    data_regrid = np.stack([ # Interpolate each time step (vectorized in memory, not explicit loop)
                        interpolate.griddata(points, data[t].ravel(), (X, Y), method='linear')
                        for t in range(nt)
                    ])

                    #---------Debugging------------
                    print("              after regrid shape", data_regrid.shape,
                    "            min/max:", np.nanmin(data_regrid), np.nanmax(data_regrid),
                    "            nans fraction:", np.isnan(data_regrid).mean())

                    data=data_regrid

                    alldata_matrix[ex,m,en,:,:,:]=data[0:nyears,:,:]

                    #Now, go through the regions and make regional averages:
                    for r in range(0,nregions):
                        if regions[r]=='GLB': reglim=[0,360,-90,90]
                        if regions[r]=='GLB-LND': reglim=[0,360,-90,90] 
                        if regions[r]=='IND': reglim=[65,95,5,35] 
                        if regions[r]=='IND-LND': reglim=[65,95,5,35] 
                        if regions[r]=='5-35N-LND': reglim=[0,360,5,35]
                        if regions[r]=='10-30N-LND': reglim=[0,360,10,30]
                        if regions[r]=='30-50N-LND': reglim=[0,360,30,50]
                        if regions[r]=='50-70N-LND': reglim=[0,360,50,70]
                        if regions[r]=='10-30S-LND': reglim=[0,360,-30,-10]
                        if regions[r]=='30-50S-LND': reglim=[0,360,-50,-30]
                        if regions[r]=='50-70S-LND': reglim=[0,360,-70,-50]                                                
                        lon_min, lon_max, lat_min, lat_max = reglim
                        #lonmin_index = np.searchsorted(lon_values, lon_min, side='left')
                        #lonmax_index = np.searchsorted(lon_values, lon_max, side='left')                    
                        #latmin_index = np.searchsorted(lat_values, lat_min, side='left')
                        #latmax_index = np.searchsorted(lat_values, lat_max, side='left')
                        # ensure lat_values is ascending now
                        lonmin_index = np.searchsorted(lon_values, lon_min, side='left')
                        lonmax_index = np.searchsorted(lon_values, lon_max, side='right')
                        latmin_index = np.searchsorted(lat_values, lat_min, side='left')
                        latmax_index = np.searchsorted(lat_values, lat_max, side='right')
                        # guard against empty slices
                        if lonmin_index >= lonmax_index or latmin_index >= latmax_index:
                            print(f"Region {regions[r]} produced empty slice. Skipping.")
                            continue
                        regweights=weights[latmin_index:latmax_index]

                        data_reg=data[:,latmin_index:latmax_index,lonmin_index:lonmax_index]
                        
                        for y in range(0,nyears):
                            data_reg_yr=data_reg[y,:,:]
                            if regions[r][-3:]=='LND':
                                #multiply by land fraction
                                #data_reg_yr=data_reg_yr*landfrac[latmin_index:latmax_index,lonmin_index:lonmax_index]
                                data_reg_yr=data_reg_yr*landmask[latmin_index:latmax_index,lonmin_index:lonmax_index]
                            var_zonavg=np.nanmean(data_reg_yr,axis=1)
                            indices = ~np.isnan(var_zonavg)
                            if np.sum(indices)>0:
                                regavg=np.average(var_zonavg[indices], weights=regweights[indices])
                                #alldata=np.empty((nexp,nmodels,nens,nregions))
                                alldata[ex,m,en,r,y]=regavg
                            else:
                                alldata[ex,m,en,r,y]=np.nan
                    print('           ------> annual mean '+experiments[ex]+' '+chosenvar+' for '+regions[0]+' and '+regions[4]+' for first ens. member is: '+str(int(np.nanmean(alldata[ex,m,en,0,:])))+' and '+str(int(np.nanmean(alldata[ex,m,en,4,:]))))
            elif len(matches)==0:
                print('No file found (or not enough ens members) for string '+filestring+'...')

    if chosenvar=='tas':
        alldata=alldata-273.15
        alldata_matrix=alldata_matrix-273.15
    if chosenvar=='pr': alldata=alldata*86400

    #alldata=np.empty((nexp,nmodels,nens,nregions,nyears))
    alldataEM=np.nanmean(alldata,2) #-->((nexp,nmodels,nregions,nyears))
    alldataEM_matrix=np.nanmean(alldata_matrix,2) #-->((nexp,nmodels,nyears,nlat,nlon))

    #Only use models that have data for all three experiments:
    # Check which models have valid (non-nan) data across *all experiments*
    valid_models = []
    for m in range(alldataEM.shape[1]):
        # Extract data for this model, for GLB, nan-mean of all years
        data_m = np.nanmean(alldataEM[:, m, 0, :],axis=1)
        # Check if there are any NaNs
        if not np.isnan(data_m).any():
            valid_models.append(m)

    # Slice the data to include only valid models
    alldataEM_valid = alldataEM[:, valid_models, :, :]
    alldataEM_matrix_valid=alldataEM_matrix[:, valid_models, :, :,:]
    # Update your model list accordingly
    models_valid = [allmodels[m] for m in valid_models]
    print(' ')
    print('Models that have data for all three experiments:')
    print(models)
    print(' ')

    np.save('DAMIPdata_tas',alldataEM_valid)
    np.save('DAMIPdata_maps_tas',alldataEM_matrix_valid)
    np.save('DAMIPmodels_tas',models_valid)
    #np.save('DAMIPdata_SH_tas',alldataEM_valid)
    #np.save('DAMIPdata_SH_maps_tas',alldataEM_matrix_valid)
    #np.save('DAMIPmodels_SH_tas',models_valid)    
    alldataEM=alldataEM_valid
    models=models_valid
    nmodels=len(models)

else:
    if doSH:
        alldataEM=np.load('DAMIPdata_SH_tas.npy') #((nexp,nmodels,nregions,nyears))
        alldataEM_matrix=np.load('DAMIPdata_SH_maps_tas.npy') #((nexp,nmodels,nyears,nlat,nlon))
        models=np.load('DAMIPmodels_SH_tas.npy')            
    else:
        alldataEM=np.load('DAMIPdata_tas.npy') #((nexp,nmodels,nregions,nyears))
        alldataEM_matrix=np.load('DAMIPdata_maps_tas.npy') #((nexp,nmodels,nyears,nlat,nlon))
        models=np.load('DAMIPmodels_tas.npy')

    nmodels=len(models)

#print('Printing all ensemble members of historical, GLBmean, first year, all models and 3 ens members:')
#print(alldata[0,:,:,0,0])
#stop


nyears=40 #max no of years is 1975-2014
years=np.linspace(1975,2014,nyears)
years_rel = years - years[0]  # makes 1975 = 0, 2014 = 39

if dotrends:
    alldata_trends=np.empty((nexp,nmodels,nregions,3)) #last dimension is slope*10, p-value and intercept
    alldata_trends[:]=np.nan
    alldata_trends_matrix=np.empty((nexp,nmodels,nlat,nlon,2))
    alldata_trends_matrix[:]=np.nan
    for ex in range(0,nexp):
        print('---Calculating trends for '+experiments[ex]+'---')
        for m in range(0,nmodels):
            for r in range(0,nregions):
                data=alldataEM[ex,m,r,0:40] #just pick out the annual means of 1975-2014
                indices = ~np.isnan(data)
                #trend=np.polyfit(years[indices],data[indices],1)
                #alldata_trends[ex,m,r] = trend[0] * 10 #Calculate trend per decade (slope * 10)
                if np.sum(indices)>0:
                    slope, intercept, r_value, p_value, std_err = stats.linregress(years_rel[indices], data[indices])
                    alldata_trends[ex,m,r,0] = slope * 10 #Calculate trend per decade (slope * 10)
                    alldata_trends[ex,m,r,1] = p_value
                    alldata_trends[ex,m,r,2] = intercept
                else:
                    alldata_trends[ex,m,r,:] = np.nan
            for la in range(0,nlat):
                for lo in range(0,nlon):
                    data=alldataEM_matrix[ex,m,0:40,la,lo] #just pick out the annual means of 1975-2014
                    indices = ~np.isnan(data)
                    if np.sum(indices)>0:
                        slope, intercept, r_value, p_value, std_err = stats.linregress(years_rel[indices], data[indices])
                        alldata_trends_matrix[ex,m,la,lo,0] = slope * 10 #Calculate trend per decade (slope * 10)
                        alldata_trends_matrix[ex,m,la,lo,1] = p_value
                    else:
                        alldata_trends_matrix[ex,m,la,lo,:] = np.nan                

    np.save('DAMIPtrends_tas',alldata_trends)
    np.save('DAMIPtrends_maps_tas',alldata_trends_matrix)
    #np.save('DAMIPtrends_SH_tas',alldata_trends)
    #np.save('DAMIPtrends_SH_maps_tas',alldata_trends_matrix)    
else:
    if doSH:
        alldata_trends=np.load('DAMIPtrends_SH_tas.npy')
        alldata_trends_matrix=np.load('DAMIPtrends_SH_maps_tas.npy')    
    else:
        alldata_trends=np.load('DAMIPtrends_tas.npy')
        alldata_trends_matrix=np.load('DAMIPtrends_maps_tas.npy')

#alldata_trends=np.empty((nexp,nmodels,nregions,2))

# Compute model means (over models) 
#alldata_trends=np.empty((nexp,nmodels,nregions,3)) #last dimension is slope*10, p-value and intercept
alldata_trends_MMM = np.nanmean(alldata_trends,axis=1)  # shape (nexp, nregions,3)

# Define colors for experiments
colors = {
    'historical': 'gray',
    'hist-GHG': 'orange',
    'hist-aer': 'skyblue'
}



#----------------Create three-panel FIG.2 with custom layout----------------------------------------

fig = plt.figure(figsize=(15, 8))
gs = fig.add_gridspec(2, 5, hspace=0.42, wspace=0.6)

# 2x5 grid indexing:
# panel a -> top-left 3 cells ; panel b -> bottom-left 3 cells ;
# panel c -> the two rightmost columns (both rows)
ax_ts = fig.add_subplot(gs[0, 0:3])
ax_map = fig.add_subplot(gs[1, 0:3], projection=ccrs.PlateCarree())
ax_bar = fig.add_subplot(gs[:, 3:5])

expstyles=['solid','dotted','dashed']
expcolors=['gray','peru', 'steelblue']

#Data for India line plot from 1850-2014
alldataEM_MMM_IND_18502014=np.load('alldataEM_MMM_IND_1850-2014.npy') #((nexp,nyears))
alldataEM_allmodels_IND_18502014=np.load('alldataEM_allmodels_IND_1850-2014.npy') #((nexp,nmodels,nyears))

#---------Create line plot (panel a)-----
ax=ax_ts

#Using this data for plot: #alldata_trends_MMM=np.empty((nexp,nregions,3)) #last dimension is slope*10, p-value and intercept
years = np.arange(1975, 2015) 
years_all = np.arange(1850, 2015) 

# --- Baseline normalization (done once before plotting) ---
baseline_start, baseline_end = 1850, 1900
iy0 = baseline_start - 1850
iy1 = baseline_end - 1850 + 1

# Calculate anomalies relative to each model's own baseline
alldataEM_allmodels_IND_anom = alldataEM_allmodels_IND_18502014.copy()
for ex in range(nexp):
    model_means = np.mean(alldataEM_allmodels_IND_18502014[ex, :, iy0:iy1], axis=1, keepdims=True)
    alldataEM_allmodels_IND_anom[ex, :, :] -= model_means

# Compute multi-model mean and spread
alldataEM_MMM_IND_anom = np.mean(alldataEM_allmodels_IND_anom, axis=1)
alldataEM_STD_IND_anom = np.std(alldataEM_allmodels_IND_anom, axis=1)

# --- Plot anomalies ---
#plotregs=['GLB-LND','IND-LND']
plotregs=['IND-LND']
# India region
inds=[regions.index(r) for r in plotregs]
print('----------------inds is now: ', inds)

years_all = np.arange(1850, 2015)
years = np.arange(1975, 2015)
years_rel = years - 1975  # for the linear fit

regstyle=['dashed','solid']
regstyle=['solid']
ax.axhline(0, color='k', linewidth=0.8)
for r in range(len(inds)):
    for ex in range(nexp):
        mean_anom = alldataEM_MMM_IND_anom[ex, :]
        std_anom = alldataEM_STD_IND_anom[ex, :]

        # plot multi-model mean anomalies
        ax.plot(years_all, mean_anom, color=expcolors[ex], linestyle=regstyle[r],
                linewidth=1.5, label=f"{experiments[ex]} 1975-2014 trend: {alldata_trends_MMM[ex,inds[r],0]:.2f}°C/dec")

        print(regions[inds[r]]+' trend in experiment '+experiments[ex]+': '+str(alldata_trends_MMM[ex,inds[r],0])+' °C/decade')
        # shaded spread (±1 std across models)
        ax.fill_between(years_all, mean_anom - std_anom, mean_anom + std_anom,
                        color=expcolors[ex], alpha=0.15, linewidth=0)

        # compute trend line fitted to anomalies
        # note: y = slope_per_decade * (year_rel / 10) + intercept_adj
        slope_decade = alldata_trends_MMM[ex, inds[r], 0]
        intercept = alldata_trends_MMM[ex, inds[r], 2]
        
        # find anomaly baseline offset at 1975 (so trend line starts at same level)
        y1975 = np.interp(1975, years_all, mean_anom)
        yfit = y1975 + (slope_decade / 10) * years_rel  # scaled by decades

        # plot trend line
        #ax.plot(years, yfit, color=expcolors[ex], linestyle='solid', linewidth=2.0)
        ax.plot(years, yfit, color=expcolors[ex], linestyle=regstyle[r],linewidth=3.0)


ax.legend()

# Customize axes
ax.set_xlabel('Years', fontsize=12)
ax.set_xlim([1849, 2015])
ax.set_ylabel('Temperature anomaly (°C)', fontsize=12)
ax.set_title('Model-mean temperature evolution over South Asia')
ax.text(-0.08, 1.05, '(a)', transform=ax.transAxes, va='bottom', ha='left', fontsize=12, fontweight='bold', clip_on=False)

#---------Create map panel (panel b)-----
# Use the same trend field as panel (a) in the dedicated map figure below,
# but restrict the view to 10-30N.
mean_trend = np.nanmean(alldata_trends_matrix[:,:,:,:,0], axis=1)  # shape (nexp, nlat, nlon)
Lon, Lat = np.meshgrid(lon_values, lat_values)

# Avoid the 0-degree seam by adding a cyclic longitude point.
map_field_cyclic, lon_cyclic = add_cyclic_point(mean_trend[0], coord=lon_values)
Lon_cyclic, Lat_cyclic = np.meshgrid(lon_cyclic, lat_values)

vmin_map, vmax_map = -0.4, 0.4
cf = ax_map.contourf(
    Lon_cyclic, Lat_cyclic, map_field_cyclic,
    levels=np.linspace(vmin_map, vmax_map, 21),
    transform=ccrs.PlateCarree(),
    cmap='RdBu_r',
    extend='both'
)
ax_map.coastlines(linewidth=0.5)
ax_map.add_feature(cfeature.BORDERS, linewidth=0.3)
ax_map.set_extent([-179.9, 179.9, -5, 50], crs=ccrs.PlateCarree())
ax_map.set_aspect('auto')
# Highlight the 10-30N latitude band used in the regional analysis.
for lat_line in [10, 30]:
    ax_map.plot([-179.9, 179.9], [lat_line, lat_line], color='black', linewidth=1.1,
                transform=ccrs.PlateCarree(), zorder=6)
ax_map.set_title('historical 1975-2014 trend (°C / decade)')
ax_map.text(-0.08, 1.05, '(b)', transform=ax_map.transAxes, va='bottom', ha='left', fontsize=12, fontweight='bold', clip_on=False)
cbar = fig.colorbar(cf, ax=ax_map, orientation='horizontal', pad=0.05, shrink=0.9, fraction=0.08, aspect=40, ticks=np.linspace(vmin_map, vmax_map, 5))
cbar.ax.tick_params(labelsize=9)
cbar.set_label('°C/decade')


#---------Create bar plot (panel c)-----
ax=ax_bar

x = np.arange(nregions)  # positions for the two region groups
width = 0.25             # bar width

# Function to darken a color (for bar edges)
def darken(color, amount=0.5):
    c = mcolors.to_rgb(color)
    return tuple(max(0, min(1, c_i * amount)) for c_i in c)


#Using this data for plot: 
# alldata_trends_MMM=np.empty((nexp,nregions,3)) #last dimension is slope*10, p-value and intercept
# alldata_trends=np.empty((nexp,nmodels,nregions,3)) #last dimension is slope*10, p-value and intercept

# Compute model spread (std of slopes) across models for each experiment & region
alldata_trends_STD = np.std(alldata_trends[:, :, :, 0], axis=1)  # std across models for slopes


print(regions)
#regions=['GLB-LND','50-70N-LND','30-50N-LND','10-30N-LND','IND-LND']
newregions=['GLB-LND','IND-LND','10-30N-LND','30-50N-LND','50-70N-LND']
if doSH: newregions=['GLB-LND','IND-LND','10-30S-LND','30-50S-LND','50-70S-LND']

print(newregions)

# Reorder to keep GLB-LND, IND-LND and 10-30N/S-LND first for panel c.
idx_order = [regions.index(r) for r in newregions]
alldata_trends_reordered = alldata_trends[:, :, idx_order, :]
alldata_trends_MMM_reordered = alldata_trends_MMM[:, idx_order, :]
alldata_trends_STD_reordered = alldata_trends_STD[:, idx_order]
obstrends_reordered = obstrends[idx_order, :]

bar_regions = newregions[:3]
bar_idx = [newregions.index(r) for r in bar_regions]

alldata_trends_MMM_bar = alldata_trends_MMM_reordered[:, bar_idx, :]
alldata_trends_STD_bar = alldata_trends_STD_reordered[:, bar_idx]
obstrends_bar = obstrends_reordered[bar_idx, :]

regions = newregions

ind_aertrend=alldata_trends_reordered[2,:,1,0]
ind_ghgtrend=alldata_trends_reordered[1,:,1,0]
#Perfor t-test to check if the trends are significantly different:
t_stat, p_value = ttest_ind(ind_aertrend, ind_ghgtrend, nan_policy='omit')
print("T-test for IND-LND trends (AER vs GHG): t-statistic = {:.3f}, p-value = {:.3f}".format(t_stat, p_value)) 



x = np.arange(len(bar_regions))

#obstrends=np.empty((nregions,4))

# Plot bars with whiskers
bars = []
for ex, label in enumerate(['historical', 'hist-GHG', 'hist-aer']):
    xpos = x - width/2 if ex == 0 else x + width/2  # GHG and AER overlap slightly
    bar = ax.bar(
        xpos, alldata_trends_MMM_bar[ex, :, 0], width,
        yerr=alldata_trends_STD_bar[ex, :],
        capsize=2.5, linewidth=1.0,
        edgecolor=darken(expcolors[ex], 0.7),
        ecolor=expcolors[ex],
        error_kw={'elinewidth': 1, 'capthick': 0.8},
        color=expcolors[ex], alpha=0.9 if ex < 2 else 0.6,
        label=label
    )
    bars.append(bar)

# Add observation-mean diamonds (mean over the 4 observational datasets) above historical bars,
# with +/-1 std whiskers from the 4 observational datasets.
obs_mean_trends = np.nanmean(obstrends_bar, axis=1)
obs_std_trends = np.nanstd(obstrends_bar, axis=1)
obs_x = x - 0.1 - width/2
ax.errorbar(
    obs_x, obs_mean_trends, yerr=obs_std_trends,
    fmt='none', ecolor='black', elinewidth=1.1, capsize=3, capthick=1.1,
    zorder=4
)
ax.scatter(
    obs_x, obs_mean_trends,
    marker='D', s=45, facecolor='grey', edgecolor='black', linewidth=1.0,
    zorder=5, label='Obs mean (4 datasets)'
)

# --- Compute percentage contributions (hist-GHG and hist-aer relative to historical) ---
pct_GHG = 100 * alldata_trends_MMM_bar[1, :, 0] / alldata_trends_MMM_bar[0, :, 0]
pct_AER = 100 * alldata_trends_MMM_bar[2, :, 0] / alldata_trends_MMM_bar[0, :, 0]

"""
# --- Add percent labels near whiskers ---
for i, xi in enumerate(x):
    # Positions of whisker ends
    y_ghg_top = alldata_trends_MMM[1, i, 0] + alldata_trends_STD[1, i]
    y_aer_bottom = alldata_trends_MMM[2, i, 0] - alldata_trends_STD[2, i]

    # hist-GHG label: slightly above whisker and a bit right
    ax.text(
        xi + width/2 + 0.03, y_ghg_top + 0.01,
        f"{pct_GHG[i]:.0f}%", ha='center', va='bottom',
        fontsize=9, color=expcolors[1], fontweight='bold'
    )

    # hist-aer label: slightly below whisker and aligned center
    ax.text(
        xi + width/2, y_aer_bottom - 0.02,
        f"{pct_AER[i]:.0f}%", ha='center', va='top',
        fontsize=9, color=expcolors[2], fontweight='bold'
    )
"""
    
# --- Aesthetics ---
ax.set_xticks(x)
bar_labels = ['Global land', 'South Asia land', '10-30N land']
if doSH:
    bar_labels = ['Global land', 'South Asia land', '10-30S land']
ax.set_xticklabels(bar_labels, fontsize=11)
ax.set_ylabel('Temperature trend (°C / decade)', fontsize=12)# labelpad=14)
ax.set_title('1975-2014 model-mean temperature trends')
ax.axhline(0, color='k', linewidth=0.8)
ax.legend(fontsize=10, loc='lower left', frameon=False)
ax.text(-0.08, 1.05, '(c)', transform=ax.transAxes, va='bottom', ha='left', fontsize=12, fontweight='bold', clip_on=False)

if doSH: ax.set_ylim([-0.2,0.62])
# Tighten layout if needed
ax.margins(y=0.1)

figname='FIG2_DAMIP_v4.png'
if doSH: figname='FIGS2_DAMIP_SH_v4.png'

plt.savefig(figname, bbox_inches='tight', dpi=150)



"""
fig, ax = plt.subplots(figsize=(15, 10))

#---------Supplement: Plot each individual model line-----
years_all = np.arange(1850, 2015)
years = np.arange(1975, 2015)
years_rel = years - 1975

expstyles = ['solid', 'dotted', 'dashed']

# Choose a colormap for individual models
#import matplotlib.cm as cm
#nmodels = alldataEM_allmodels_IND_anom.shape[1]
cmap = get_cmap('tab20', nmodels)  # can change to 'tab10' or other

ax.axhline(0, color='k', linewidth=0.8)

# India region
ind=[regions.index(r) for r in ['IND-LND']]
r=ind[0]

#for ex in range(nexp):
for ex in range(0,1):
    slope_decade = alldata_trends_MMM[ex, r, 0]
    intercept = alldata_trends_MMM[ex, r, 2]

    for m in range(nmodels):
        model_anom = alldataEM_allmodels_IND_anom[ex, m, :]

        # plot individual model anomaly
        if ex==0: ax.plot(years_all, model_anom, color=cmap(m), linestyle=expstyles[ex],
                linewidth=1.0, alpha=0.8,label=models[m])
        if ex!=0: ax.plot(years_all, model_anom, color=cmap(m), linestyle=expstyles[ex],
                linewidth=1.0, alpha=0.8)

    ## Plot experiment trend line fitted to MMM anomalies
    #mean_anom = alldataEM_MMM_IND_anom[ex, :]
    #y1975 = np.interp(1975, years_all, mean_anom)
    #yfit = y1975 + (slope_decade / 10) * years_rel
    #ax.plot(years, yfit, color=expcolors[ex], linestyle='solid', linewidth=2.0,
    #        label=f"{experiments[ex]}, 1975–2014 trend: {slope_decade:.2f}°C/dec")
    # plot multi-model mean anomalies
    mean_anom = alldataEM_MMM_IND_anom[ex, :]
    ax.plot(years_all, mean_anom, color='olive', linestyle=expstyles[ex],
            linewidth=1.5, label=f"{experiments[ex]}, 1975–2014 trend: {alldata_trends_MMM[ex,r,0]:.2f}°C/dec")

ax.legend()
ax.set_xlabel('Years', fontsize=12)
ax.set_xlim([1920, 2015])
#ax.set_ylim([-1.5, 2.5])
ax.set_ylabel('Temperature anomaly (°C)', fontsize=12)
ax.set_title('Individual model temperature anomalies over India')
ax.legend()

#plt.tight_layout()
plt.savefig('FIGS2_DAMIPhist_individualmodels.png')

"""





#alldata_trends=np.empty((nexp,nmodels,nregions,2))
#alldata_trends_matrix=np.empty((nexp,nmodels,nlat,nlon,2))

# Compute model mean trend
mean_trend = np.nanmean(alldata_trends_matrix[:,:,:,:,0], axis=1)  # shape (nexp, nlat, nlon)

# Compute sign agreement mask (True where ≥75% agree on the sign)
sign_agreement = np.sum(np.sign(alldata_trends_matrix[:,:,:,:,0]) == np.sign(mean_trend[:, None, :, :]), axis=1) / nmodels >= 0.75

# Set up projection and figure
proj = ccrs.Robinson(central_longitude=0)
proj_zoom = ccrs.PlateCarree()

fig = plt.figure(figsize=(15, 7))
gs = fig.add_gridspec(2, 3, hspace=0.18, wspace=0.08)

# Top row with Robinson projection
axes_top = [fig.add_subplot(gs[0, i], projection=proj) for i in range(3)]
# Bottom row with PlateCarree projection
axes_bottom = [fig.add_subplot(gs[1, i], projection=proj_zoom) for i in range(3)]


# Choose common color limits for comparability
vmin, vmax = -0.4, 0.4

Lon, Lat = np.meshgrid(lon_values, lat_values)
panel_labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']

for i, ax in enumerate(axes_top):
    ax.set_title(experiments[i])
    ax.text(0.02, 0.98, panel_labels[i], transform=ax.transAxes, va='top', ha='left', fontsize=11, fontweight='bold', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1.5))
    ax.coastlines(linewidth=0.5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3)
    ax.set_global()

    # Filled contours for the model mean trend
    cf = ax.contourf(   
        Lon, Lat, mean_trend[i],
        levels=np.linspace(vmin, vmax, 21),
        transform=ccrs.PlateCarree(),
        cmap='RdBu_r',
        extend='both'
    )
    
    # Add colorbar below each panel in top row
    cbar = plt.colorbar(
        cf,
        ax=ax,
        orientation='horizontal',
        pad=0.04,
        shrink=0.9,
        ticks=np.linspace(vmin, vmax, 5)
    )
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label('°C/decade')


vmins, vmaxes = [-0.25,-0.35,-0.15],[0.25,0.35,0.15]
# Bottom row: zoomed to Asia
for i, ax in enumerate(axes_bottom):
    ax.text(0.02, 0.98, panel_labels[i + 3], transform=ax.transAxes, va='top', ha='left', fontsize=11, fontweight='bold', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1.5))
    ax.coastlines(linewidth=0.5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3)
    
    # Filled contours for the model mean trend
    cf = ax.contourf(   
        Lon, Lat, mean_trend[i],
        levels=np.linspace(vmins[i], vmaxes[i], 21),
        transform=ccrs.PlateCarree(),
        cmap='RdBu_r',
        extend='both'
    )
    
    # Zoom to Asia
    #ax.set_extent([60, 130, -5, 42], crs=ccrs.PlateCarree())
    ax.set_extent([65, 95, 5, 35], crs=ccrs.PlateCarree()) #SAS

    # Add colorbar below each panel in bottom row
    cbar = plt.colorbar(
        cf,
        ax=ax,
        orientation='horizontal',
        pad=0.04,
        shrink=0.9,
        ticks=np.linspace(vmins[i], vmaxes[i], 5)
    )
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label('°C/decade')


plt.savefig('FIG_DAMIP_maps_v4.png')


stop


noOfRows=1
noOfCols=3                                    
fig, axes = plt.subplots(nrows=noOfRows, ncols=noOfCols, figsize=(15,8), subplot_kw=dict(projection=ccrs.Robinson()))

#Combining two color schemes, see https://matplotlib.org/tutorials/colors/colormaps.html
colors1 = plt.cm.pink(np.linspace(0, 1, 128)) #works when the lower one, as it fades to white#
#colors2 = plt.cm.BuGn(np.linspace(0., 1, 128)) #works when the upper one, as it fades FROM white
colors2 = np.flip(plt.cm.bone(np.linspace(0., 1, 128)),axis=0) #must be flipped when the upper one, as it fades TO white
# combine them and build a new colormap
colors = np.vstack((colors1, colors2))
cmapBlueUp = mcolors.LinearSegmentedColormap.from_list('my_colormap', colors)
#cmap =plt.get_cmap('copper') 
cmapRedUp=cmapBlueUp.reversed()

cmap=cmapRedUp


mainfontsize=12
minlim=-0.5
maxlim=0.5
unit='[C]'
# Compute model mean trend
mean_trend = np.nanmean(alldata_trends_matrix[:,:,:,:,0], axis=1)  # shape (nexp, nlat, nlon)

# Compute sign agreement mask (True where ≥75% agree on the sign)
sign_agreement = np.sum(np.sign(alldata_trends_matrix[:,:,:,:,0]) == np.sign(mean_trend[:, None, :, :]), axis=1) / nmodels >= 0.75

for c in range(0,noOfCols):
    ax=axes[c]
    h1 = ax.pcolormesh(lon_values, lat_values, np.squeeze(mean_trend[c,:,:]), transform=ccrs.PlateCarree(), cmap=cmap, vmin=minlim, vmax=maxlim, rasterized=True)
    # Add coastlines
    ax.coastlines(resolution='110m', linewidth=1)
    ax.set_title(experiments[c])

posplot = ax.get_position() #Get the position of the current panel plot
poscb   = [posplot.x1+0.005, posplot.y0,  posplot.width/20., posplot.height] #Wanted position of colorbar
cb_ax = fig.add_axes(poscb) #Add an extra axes only for the colorbar, to avoid it shrinking only the panels with colorbars
cbar = fig.colorbar(h1, cax=cb_ax,orientation="vertical",extend='both')
cbar.ax.tick_params(size=0,labelsize=mainfontsize*0.9) #size=0 to remove the ticks on the righthand side of the colorbar
cbar.set_label(unit, rotation=90,fontsize=mainfontsize*0.8)



#plt.tight_layout()
figname='FIG_DAMIP_maps.png'


plt.subplots_adjust(hspace=0.05, wspace=0.05)  
fig.savefig(figname,bbox_inches='tight', facecolor='white', dpi=100)

















stop



# Plot time series:
for r in range(0,nregions): #just india
    if regions[r]=='GLB' or regions[r]=='IND-LND':
        print('Plotting '+regions[r])
        if regions[r]=='GLB': regcolor='green'
        if regions[r]=='IND-LND': regcolor='black'
        for ex in range(0,nexp):
            print('   ..'+experiments[ex])
            slope_decade = alldata_trends_MMM[ex, r, 0]
            intercept = alldata_trends_MMM[ex, r, 2]
            #yfit = intercept + (slope_decade / 10) * years  # divide by 10 to get per year slope again
            yfit = intercept+(slope_decade / 10) * years_rel  # try skipping the intercept to get comparable temp change lines for global and India?
            ax.plot(years, yfit, width, color=regcolor, linestyle=expstyles[ex],label=regions[r]+', '+experiments[ex])

            #plot the actual annual mean temperatures
            alldataEM_MMM=np.nanmean(alldataEM,axis=1)#)=np.load('DAMIPdata_tas.npy') #((nexp,nmodels,nregions,nyears))
            ax.plot(years, alldataEM_MMM[ex,r,:], width, color=regcolor, linestyle=expstyles[ex],linewidth=0.5,label=regions[r]+', '+experiments[ex])

