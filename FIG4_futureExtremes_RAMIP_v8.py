
from multiprocessing.resource_sharer import stop

import xarray as xr
import glob
import fnmatch
import os
import numpy as np
import matplotlib.pyplot as plt
plt.switch_backend('agg')
from matplotlib.cm import get_cmap
from matplotlib.lines import Line2D
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from func_get_var import func_get_var
#from scipy.stats import ttest_ind
#import scipy.stats as stats
from scipy.interpolate import RegularGridInterpolator
from func_makeRegion import func_makeRegion
from netCDF4 import Dataset
from scipy.stats import ttest_ind, ttest_1samp

def get_var_with_fallback(filepath, primary_name, fallback_name):
    """
    Attempt to retrieve a variable from a NetCDF file.
    If the primary name fails, try the fallback name.
    Useful for handling files with varying dimension naming conventions (e.g., 'lat'/'latitude').
    """
    try:
        return func_get_var(filepath, primary_name)
    except (KeyError, ValueError):
        try:
            return func_get_var(filepath, fallback_name)
        except (KeyError, ValueError):
            raise KeyError(f"Could not find '{primary_name}' or '{fallback_name}' in {filepath}")

datadir='/div/nac/projects/ramip/processed/ETCCDI/'
datadir_maps='/div/nac/projects/ramip/processed/epochs_nc/'


doread=0

doreldiff=0
doabsdiff=1
absrel='_abs'
if doreldiff: absrel='_rel'

#variables=['txx','tx90p','wsdi','rx5day','rx1day']
#variables=['txx','tx90p','wsdi','tr','txn','rx5day']
variables=['txx','tx90p','wsdi','txn','rx5day','rx1day']
#variables=['txx','tx90p','wsdi','tr','rx5day']
#variables=['txx','txn','wsdi','rx5day','rx1day']
#variables=['txx','tx90p','wsdi','tr','su']#,'rx5day']
#variablenames=["Warmest day","Percent of days with txx > 90th perc","Warm spell duration index","Number of tropical nights","Number of summer days"]
#variables=['cdd','rx5day','rx1day','r95p','r99p']#,'rx5day']
nvars=len(variables)

year_start=2015
year_end=2049
years=np.linspace(year_start,year_end,35)

regions=['GLB','IND','IND_IGP']
nregions=len(regions)
regcolors=['green','black']

chosenseas=0 #0 is ANN, 2 is JJA
seasons=['Ann', 'MAM', 'JJA', 'SON', 'DJF', 'MJJAS', 'NDJFM']

#experiments=['ssp370','ssp370-126aer','ssp370-SAS126aer']
experiments=['ssp370','ssp370-126aer','ssp370-sas126aer']
nexp=len(experiments)


models=['CanESM5-1','CESM2','CNRM-ESM2-1','EC-Earth3-AerChem','SPEAR','GISS-E2-1-G','MIROC6','MRI-ESM2-0','NorESM2-LM','UKESM1-0-LL']
allmodels=['CanESM5-1','CESM2','CNRM-ESM2-1','EC-Earth3-AerChem','SPEAR','GISS','MIROC','MRI-ESM2-0','NorESM2-LM','UKESM1-0-LL'] #somewhat shorter names for some..
modelcolors=[(51/256, 34/256, 136/256),(102/256,153/256,204/256),(136/256,204/256,238/256),(68/256,170/256,153/256),(17/256,119/256,51/256),(153/256,153/256,51/256),
             (221/256,204/256,119/256),(102/256,17/256,0/256),(204/256,102/256,119/256),(170/256,68/256,153/256)]
#allmodels=['CanESM5-1','CESM2','CNRM-ESM2-1','EC-Earth3-AerChem','GISS','MRI-ESM2-0','NorESM2-LM','UKESM1-0-LL'] #somewhat shorter names for some..
models=allmodels
nmodels=len(models)
nallmodels=len(allmodels)

#latlonfile='/div/nac/projects/ramip/processed/ETCCDI/CNRM-ESM2-1/ssp370/ens_means/txxETCCDI_yr_CNRM-ESM2-1_ssp370_2015-2051.nc'
#latlonfile=datadir_maps+'tas/epochs_tas_UKESM1-0-LL_r9i1p1f2_ssp370.nc'
latlonfile = '/div/qbo/users/bjornhs/AnthroTemp/2023/landfrac_GFgrid.nc'
ds = xr.open_dataset(latlonfile)
target_lats=np.array(func_get_var(latlonfile,'lat'))
target_lons=np.array(func_get_var(latlonfile,'lon'))
# Create the target meshgrid for lat/lon (needed for interpolation points)
target_lon_grid, target_lat_grid = np.meshgrid(target_lons, target_lats)
# Flatten the meshgrid to pass as (N, 2) points to interpolator
interp_points = np.column_stack((target_lat_grid.ravel(), target_lon_grid.ravel()))
new_nlat = len(target_lats)
new_nlon = len(target_lons)

latr = np.deg2rad(target_lats)
weights = np.cos(latr)
nlon=len(target_lons)
nlat=len(target_lats)
# Read land fraction data
with Dataset(latlonfile, 'r') as nc:
    landfrac = np.squeeze(nc.variables['landfrac'][:])  # Assuming landfrac is the name of the variable
# Create ocean mask
landfrac=np.squeeze(np.array(func_get_var(latlonfile,'landfrac')))#*0.0001)
landmask = landfrac == 1  # 0 means ocean, 1 means land
landfrac[landfrac<0.7]=np.nan
# Calculate area for each cell (assuming uniform grid with 1° x 1° resolution)
R = 6371  # Radius of the Earth in kilometers
dLon = 1  # degree longitude spacing

# Calculate area of each grid cell (in square kilometers)
area = (np.pi / nlat) * (R**2) * dLon * (1e6) * np.cos(np.radians(target_lats))  # Area in m²: dLon * (pi/180) * R² * cos(latitude)
# Expand area to 2D shape (180, 360) to match ocean_mask
area_expanded = area[:, np.newaxis] * np.ones((1, nlon))  # Shape becomes (nlat, nlon)
land_area = area_expanded[landmask]  # Extract corresponding areas for ocean cells


nens=10
nyears=35
if doread:
    alldata=np.full((nvars,nexp,nmodels,nens,nyears,nlat,nlon),np.nan) #save data for 2015-2049
    for v in range(0,nvars):
        all_files = glob.glob(os.path.join(datadir+variables[v], '*')) 
        for m in range(0,nmodels):
            print('NOW READING: '+models[m] +', '+variables[v]+'----------------')
            for e in range(0,nexp):

                #filestring=datadir+models[m]+'/'+experiments[e]+'/ens_means/'+variables[v]+'ETCCDI_yr_*.nc'
                if models[m]=='NorESM2-LM':
                    filestring=datadir+models[m]+'/'+experiments[e]+'/r*/'+variables[v]+'ETCCDI_yr_*2015-2060.nc'
                elif models[m]=='UKESM1-0-LL':
                    filestring=datadir+models[m]+'/'+experiments[e]+'/r*/'+variables[v]+'ETCCDI_yr_*2015-end.nc'
                else:
                    filestring=datadir+models[m]+'/'+experiments[e]+'/r*/'+variables[v]+'ETCCDI_yr_*2015-*.nc'
                filematch=glob.glob(filestring)  
                print('       ..number of ensemble members found for '+experiments[e]+': '+str(len(filematch)))
                if len(filematch)>0:
                    if len(filematch)>10:
                        print('WARNING: more than 10 files matching..check closer!')
                        stop
                    for ens in range(0,len(filematch)): #these are ensemble members
                        thefile=filematch[ens]
                        thevarname=variables[v]+'ETCCDI'
                        indata = func_get_var(thefile,thevarname)
                        s=np.shape(indata)
                    
                        if s[0]<35:
                            print('           ..wrong time length.. Skipping this file: '+thefile)
                            #stop
                            #alldata[v,e,m,ens,:,:,:]=np.nan
                            continue
                        else:
                            data = indata[0:35,:,:]
                            if models[m]=='UKESM1-0-LL':
                                lat_values = get_var_with_fallback(thefile, 'latitude', 'lat')
                                lon_values = get_var_with_fallback(thefile, 'longitude', 'lon')
                            else:
                                lat_values = get_var_with_fallback(thefile, 'lat', 'latitude')
                                lon_values = get_var_with_fallback(thefile, 'lon', 'longitude')

                            if models[m]=='GISS': #Issue because first abd last two latitudes are equal (-89,-89 and 89,89)
                                # Convert masked array to plain numpy + mask
                                lat = np.array(lat_values)
                                data_arr = np.array(data)  # shape (ntime, nlat, nlon)

                                # Drop the bad entries (index 1 and -2)
                                lat_clean = np.delete(lat, [1, -2])
                                data_clean = np.delete(data_arr, [1, -2], axis=1)
                                lat_values=lat_clean
                                data=data_clean

                            # Create the target meshgrid for lat/lon (needed for interpolation points)
                            target_lon_grid, target_lat_grid = np.meshgrid(target_lons, target_lats)

                            # Flatten the meshgrid to pass as (N, 2) points to interpolator
                            interp_points = np.column_stack((target_lat_grid.ravel(), target_lon_grid.ravel()))

                            # Prepare an output array
                            ntime = data.shape[0]
                            new_nlat = len(target_lats)
                            new_nlon = len(target_lons)
                            interp_data = np.empty((ntime, new_nlat, new_nlon))

                            # Interpolate each time step separately
                            #print('       ..start interpolating onto common target grid..')
                            for t in range(ntime):
                                # Create interpolator for this time step. lat_values and lon_values are individual model latlons
                                interp_func = RegularGridInterpolator((lat_values, lon_values), data[t, :, :], bounds_error=False, fill_value=np.nan)
                                # Interpolate and reshape
                                interp_slice = interp_func(interp_points).reshape(new_nlat, new_nlon)
                                interp_data[t, :, :] = interp_slice

                            alldata[v,e,m,ens,:,:,:]=interp_data
                else:
                    alldata[v,e,m,ens,:,:,:]=np.nan
                    print('No file mathing '+filestring)

    np.save('/div/nac/projects/BlackRain/India-paper/alldata_forFIG4', alldata) #save the interpolated data for all models/experiments/variables, so I don't have to do this interpolation step again when I want to make changes to the figures or do some additional analyses. The shape of alldata is (nvars,nexp,nmodels,nens,nyears,nlat,nlon), where nlat and nlon are the dimensions of the common target grid (180,360).

else:
    print('Reading in previously saved data for all models/experiments/variables from .npy file..')
    alldata=np.load('/div/nac/projects/BlackRain/India-paper/alldata_forFIG4.npy')

alldata[alldata>100000]=np.nan #remove any weird outliers that are skewing the plots
# Force tn90p for EC-Earth3-AerChem to NaN across all experiments, ensembles, years and grid cells.
if 'tn90p' in variables and 'EC-Earth3-AerChem' in models:
    v_tn90p = variables.index('tn90p')
    m_ecearth = models.index('EC-Earth3-AerChem')
    alldata[v_tn90p, :, m_ecearth, ...] = np.nan
    print('Set alldata for tn90p and EC-Earth3-AerChem to NaN.')
#alldata[:,:,5,:,:,:,:]=np.nan #MIROC, SET TO NAN FOR NOW


#alldata=np.empty((nvars,nexp,nmodels,nens,nyears,nlat,nlon)) #save data for 2015-2049


IGPmask=np.load('IGPmask.npy')

AODdata_orig=np.load('AODdata_maps.npy') #np.empty((nexp,nmodels,nens,nlat,nlon)), but for 72x144 grid!
AODdata_orig_EMMMM=np.nanmean(np.nanmean(AODdata_orig,axis=2),axis=1)
AODlonlatfile=datadir_maps+'tas/epochs_tas_UKESM1-0-LL_r9i1p1f2_ssp370.nc'
AODlon_values = np.array(func_get_var(AODlonlatfile,'lon'))
AODlat_values = np.array(func_get_var(AODlonlatfile,'lat'))
AODnlat=len(AODlat_values)
AODnlon=len(AODlon_values)
AODdata=np.empty((nexp,nlat,nlon))
#IGPmask=np.empty((nlat,nlon))
for e in range(0,nexp):
    interp_func = RegularGridInterpolator((AODlat_values, AODlon_values), AODdata_orig_EMMMM[e, :, :], bounds_error=False, fill_value=np.nan)
    interp_slice = interp_func(interp_points).reshape(new_nlat, new_nlon)
    AODdata[e,:,:]=interp_slice
#IGPmask= RegularGridInterpolator((AODlat_values, AODlon_values), IGPmask_orig, bounds_error=False, fill_value=np.nan)(interp_points).reshape(new_nlat, new_nlon)

threshold=0.65
hiAODmask = np.where(AODdata[0, :, :] > threshold, 1, np.nan) #mask of high AOD in SSP370


#alldata[3:,:,3,:,:,:]=np.nan #EC-Earth!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
#alldata[alldata > 100000]=np.nan

diffexperiments=experiments[1:]
ndiffexp=len(diffexperiments)

alldatadiff=np.full((nvars,ndiffexp,nmodels,nens,nlat,nlon),np.nan) #avg over 2035-2049 period
for v in range(0,nvars):
    for ex in range(0,ndiffexp):
        for m in range(0,nmodels):
            for ens in range(0,nens):
                case=np.nanmean(alldata[v,ex+1,m,ens,20:,:,:],axis=0) #alldata=np.empty((nvars,nexp,nmodels,nens,nyears,nlat,nlon))
                base=np.nanmean(alldata[v,0,m,ens,20:,:,:],axis=0) #ssp370
                if doabsdiff: alldatadiff[v,ex,m,ens,:,:]=case - base
                if doreldiff: alldatadiff[v,ex,m,ens,:,:]=((case - base)*100.)/base #relative difference in percent


lon_values=target_lons
lat_values=target_lats
alldata_reg=np.empty((nregions,nvars,nexp,nmodels,nens,nyears)) #LAND ONLY!
for r in range(0,nregions):
    print('Calculating all regional averages for '+regions[r])
    if regions[r]=='GLB': reglim=[0,360,-90,90]
    if regions[r]=='CHI': reglim=[95,133,20,53]
    if regions[r]=='ECHI': reglim=[105,120,25,35] #ECHI
    if regions[r]=='IND': reglim=[65,95,5,35] 
    if regions[r]=='IND_hiAOD': reglim=[65,95,5,35] 
    if regions[r]=='IND_IGP': reglim=[65,95,5,35] 
    if regions[r]=='EUR': reglim=[-15,30,40,60]
    if regions[r]=='CEUR': reglim=[-15, 20,35,47]
    if regions[r]=='USA': reglim=[360-125,360-75,30,50] 
    lonidx,latidx=func_makeRegion(np.squeeze(lon_values),np.squeeze(lat_values),reglim)

    # Longitude and latitude limits from reglim
    lon_min, lon_max, lat_min, lat_max = reglim

    # Find the indices that correspond to the longitude and latitude limits
    lonmin_index = np.searchsorted(target_lons, lon_min, side='left')   # index for lon_min
    lonmax_index = np.searchsorted(target_lons, lon_max, side='right')  # index for lon_max
    latmin_index = np.searchsorted(target_lats, lat_min, side='left')   # index for lat_min
    latmax_index = np.searchsorted(target_lats, lat_max, side='right')  # index for lat_max
    #regweights=weights[latidx]
    regweights=weights[latmin_index:latmax_index]
    for v in range(0,nvars):
        for m in range(0,nmodels):
            for e in range(0,nexp):
                    for ens in range(0,nens):
                        for t in range(0,nyears):
                                data=alldata[v,e,m,ens,t,:,:]*landfrac
                                if regions[r]=='IND_IGP': data=data*IGPmask #NaN all over but just 1 where IGP mask is 1
                                thedata_reg=data[latmin_index:latmax_index,lonmin_index:lonmax_index] #alldata=np.empty((nvars,nexp,nmodels,nens,nyears,nlat,nlon)) #save data for 2015-2049
                                var_zonavg=np.nanmean(thedata_reg,axis=1)
                                indices = ~np.isnan(var_zonavg)
                                if np.sum(indices)==0:
                                    alldata_reg[r,v,e,m,ens,t]=np.nan
                                else:
                                    alldata_reg[r,v,e,m,ens,t]=np.average(var_zonavg[indices], weights=regweights[indices]) #alldata_reg=np.empty((nregions,nvars,nexp,nmodels,nens,nyears))


#alldata_reg=np.empty((nregions,nvars,nexp,nmodels,nens,nyears)) #save data for 2015-2049
alldata_reg_MMM=np.nanmean(alldata_reg,axis=3) #alldata_reg_MMM is now size ((nregions,nvars,nexp,nens,nyears))


#alldata_reg=np.empty((nregions,nvars,nexp,nmodels,nens,nyears))
alldatadiff_reg=np.full((nregions,nvars,ndiffexp,nmodels,nens),np.nan) #avg over 2035-2049 period
alldatadiff_reg_pvals=np.full((nregions,nvars,ndiffexp,nmodels,nens),np.nan)  #FIGURE OUT HOW I WANT TO DO THESE PVALS!!!
for r in range(0,nregions):
    for v in range(0,nvars):
        for ex in range(0,ndiffexp):
            for m in range(0,nmodels):
                for ens in range(0,nens):
                    case=alldata_reg[r,v,ex+1,m,ens,20:]
                    base=alldata_reg[r,v,0,m,ens,20:] #ssp370
                    tstat, pval = ttest_ind(base, case, equal_var=False, nan_policy='omit')
                    if doabsdiff: alldatadiff_reg[r,v,ex,m,ens]=np.nanmean(case) - np.nanmean(base) #average difference over 2035-2049 period
                    if doreldiff: alldatadiff_reg[r,v,ex,m,ens]=((np.nanmean(case) - np.nanmean(base))*100.)/np.nanmean(base) #average difference over 2035-2049 period
                    alldatadiff_reg_pvals[r,v,ex,m,ens]=pval

#alldatadiff_reg should give me, for a given region, variable and experimentdifference (e.g. ssp370 minus ssp370-126aer)
#a number for each model and ensemble member, so a total of around 80 values (10 ens members, 8 models with data)

#DO VIOLIN PLOT BASED ON THIS ONE, where regionally averaged before doing the difference, but where ensemble members are kept intact and not averaged over, so I have a distribution of values for each model/experiment difference (e.g. ssp370 minus ssp370-126aer) that I can plot as a violin plot. I can also do a boxplot or something like that if I want to show the median and quartiles instead of the full distribution.
chosendiffexp=1 #0 is ssp370 minus ssp370-126aer, 1 is ssp370 minus ssp370-sas126aer
chosenreg=1 #0 is GLB, 1 is IND, 2 is IND_hiAOD

#!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
#alldatadiff_reg[:,:,:,9,:]=np.nan #remove UKESM, which has a lot of weird data and is skewing the plots
#alldatadiff_reg[:,:,:,4,:]=np.nan #remove SPEAR, which don't have data
#alldatadiff_reg[:,:,:,6,:]=np.nan #remove MIROC, which don't have data
#alldatadiff_reg[:,:,:,5,:]=np.nan #MIROC, SET TO NAN FOR NOW

data_to_plot = alldatadiff_reg[chosenreg, :, chosendiffexp, :, :].reshape(nvars, -1) #reshape to (nvars, nmodels*nens)


# Matplotlib violinplot does not handle NaNs well; drop NaNs variable-by-variable.
plot_data = [data_to_plot[v, np.isfinite(data_to_plot[v, :])] for v in range(nvars)]

if np.all([arr.size == 0 for arr in plot_data]):
    raise ValueError('No finite values found for violin plot. Check region/experiment selection and upstream NaN masking.')

plt.figure(figsize=(10, 6))
plt.violinplot(plot_data, showmeans=True)

# Overlay model-wise ensemble-mean differences as colored dots.
model_cmap = plt.get_cmap('tab10')
model_colors = [model_cmap(i % 10) for i in range(nmodels)]
x_positions = np.arange(1, nvars + 1)
jitter = np.linspace(-0.16, 0.16, nmodels) if nmodels > 1 else np.array([0.0])
legend_handles = []

#alldata_reg=np.empty((nregions,nvars,nexp,nmodels,nens,nyears))
for m in range(nmodels):
    # Mean across ensemble members for each variable.
    #model_means = np.nanmean(alldatadiff_reg[chosenreg, :, chosendiffexp, m, :], axis=1)
    if doabsdiff: model_means = np.nanmean(np.nanmean(alldata_reg[chosenreg,:,chosendiffexp+1,m,:,20:], axis=1),axis=1) - np.nanmean(np.nanmean(alldata_reg[chosenreg,:,0,m,:,20:], axis=1),axis=1)
    if doreldiff: model_means = ((np.nanmean(np.nanmean(alldata_reg[chosenreg,:,chosendiffexp+1,m,:,20:], axis=1),axis=1) - np.nanmean(np.nanmean(alldata_reg[chosenreg,:,0,m,:,20:], axis=1),axis=1))*100.)/np.nanmean(np.nanmean(alldata_reg[chosenreg,:,0,m,:,20:], axis=1),axis=1)
    valid = np.isfinite(model_means)
    if np.any(valid):
        plt.scatter(
            x_positions[valid] + jitter[m],
            model_means[valid],
            s=38,
            color=model_colors[m],
            edgecolor='black',
            linewidth=0.4,
            alpha=0.95,
            zorder=3
        )
    legend_handles.append(
        Line2D(
            [0],
            [0],
            marker='o',
            color='w',
            label=models[m],
            markerfacecolor=model_colors[m],
            markeredgecolor='black',
            markeredgewidth=0.4,
            markersize=7
        )
    )

plt.xticks(np.arange(1, nvars + 1), variables)
plt.title(f'Violin plot of regional mean differences for {experiments[chosendiffexp+1]} minus {experiments[0]} in {regions[chosenreg]}')
plt.ylabel('Difference in variable (unit)')

# Keep limits sensible based on actual finite values.
all_finite = np.concatenate([arr for arr in plot_data if arr.size > 0])
if all_finite.size > 0:
    ylo = np.nanpercentile(all_finite, 2)
    yhi = np.nanpercentile(all_finite, 98)
    if np.isfinite(ylo) and np.isfinite(yhi) and yhi > ylo:
        pad = 0.1 * (yhi - ylo)
        plt.ylim(ylo - pad, yhi + pad)

plt.grid(axis='y')
plt.legend(
    handles=legend_handles,
    title='Models',
    loc='center left',
    bbox_to_anchor=(1.02, 0.5),
    fontsize=8,
    title_fontsize=9,
    frameon=True
)
plt.tight_layout(rect=[0, 0, 0.8, 1])
plt.savefig('FIG_futureExtremes_violin_' + experiments[chosendiffexp+1] + '_minus_' + experiments[0] + absrel+'_' + regions[chosenreg] + '_v8.png', dpi=400, bbox_inches='tight')

#--------------end violin plot-------------------------




#-------------------Start absolute barplots figure--------------------------------

# ---- absolute values of extremes for two experiments side-by-side ----
fig_abs = plt.figure(figsize=(14, 8))
axC_abs = fig_abs.add_subplot(111)

chosenexp_abs = 2  # default: ssp370-sas126aer; change this index to compare another experiment with ssp370

chosenregs_abs = [1, 2]        # IND, IND_hiAOD
region_names_abs = ['South Asia (all)', 'South Asia (IGP region)']
colors_abs = ['olive', 'olive']
hatches_abs = [None, '..']
edge_colors_abs = ['black', 'white']

# --- Compute stats ---
MMM_abs = []
STD_abs = []
PER_MODEL_abs = []


#alldata_reg[:,:,:,9,:,:]=np.nan #remove UKESM, which has a lot of weird data and is skewing the plots
#alldata_reg[:,:,:,4,:,:]=np.nan #remove SPEAR, which don't have data
#alldata_reg[:,:,:,6,:,:]=np.nan #remove MIROC, which don't have data
#alldatadiff_reg[:,:,:,5,:]=np.nan #MIROC, SET TO NAN FOR NOW


# For each region, collect MMM and STD for both experiments
for reg in chosenregs_abs:
    # alldata_reg dims: (region, variable, experiment, model, ensemble, year)
    # First average over the near-term period, then compute EMMM and spread.
    per_model_exp0 = np.nanmean(alldata_reg[reg, :, 0, :,:, 20:], axis=3)
    per_model_exp_chosen = np.nanmean(alldata_reg[reg, :, chosenexp_abs, :,:, 20:], axis=3)
    #per_model_exp0 = np.nanmean(alldata_reg[reg, :, 0, :, :], axis=2)
    #per_model_exp_chosen = np.nanmean(alldata_reg[reg, :, chosenexp_abs, :, :], axis=2)

    mmm_exp0 = np.nanmean(np.nanmean(per_model_exp0, axis=1), axis=1)
    mmm_exp_chosen = np.nanmean(np.nanmean(per_model_exp_chosen, axis=1), axis=1)
    std_exp0 = np.nanstd(np.nanmean(per_model_exp0, axis=2), axis=1)
    std_exp_chosen = np.nanstd(np.nanmean(per_model_exp_chosen, axis=2), axis=1)
    
    MMM_abs.append([mmm_exp0, mmm_exp_chosen])
    STD_abs.append([std_exp0, std_exp_chosen])
    PER_MODEL_abs.append([np.nanmean(per_model_exp0, axis=2), np.nanmean(per_model_exp_chosen, axis=2)])

PER_MODEL_abs = np.array(PER_MODEL_abs)

nregs_abs = len(chosenregs_abs)
nvars = len(variables)
nexp_to_plot = 2

# X-positions for bars
x = np.arange(nvars)
bar_width = 0.18
offset = 0.25

# region 1 bars (left side of each variable group)
x1_exp0 = x - offset
x1_exp_chosen = x - offset + bar_width

# region 2 bars (right side of each variable group)
x2_exp0 = x + offset
x2_exp_chosen = x + offset + bar_width

model_colors = [get_cmap('tab10')(i) for i in np.linspace(0, 1, nmodels, endpoint=False)]
dot_offsets = np.linspace(-0.38 * bar_width, 0.38 * bar_width, nmodels)

# --- Plot bars ---
for reg_idx in range(nregs_abs):
    for exp_idx in range(nexp_to_plot):
        if reg_idx == 0:
            x_pos = x1_exp0 if exp_idx == 0 else x1_exp_chosen
            label_text = experiments[0] if exp_idx == 0 else experiments[chosenexp_abs]
        else:
            x_pos = x2_exp0 if exp_idx == 0 else x2_exp_chosen
            label_text = None
        
        bar_color = colors_abs[reg_idx]
        bar_hatch = hatches_abs[reg_idx]
        alpha_val = 1.0 if exp_idx == 0 else 0.6
        
        axC_abs.bar(x_pos,MMM_abs[reg_idx][exp_idx],yerr=STD_abs[reg_idx][exp_idx],capsize=5,width=bar_width,color=bar_color,alpha=alpha_val,
            edgecolor=edge_colors_abs[reg_idx],hatch=bar_hatch,label=f'{region_names_abs[reg_idx]}: {label_text}' if label_text else None,linewidth=1.0)
        #axC_abs.bar(x_pos,MMM_abs[reg_idx][exp_idx],capsize=5,width=bar_width,color=bar_color,alpha=alpha_val,
        #    edgecolor=edge_colors_abs[reg_idx],hatch=bar_hatch,label=f'{region_names_abs[reg_idx]}: {label_text}' if label_text else None,linewidth=1.0)


        for model_idx in range(nmodels):
            axC_abs.scatter(
                x_pos + dot_offsets[model_idx],
                PER_MODEL_abs[reg_idx, exp_idx, :, model_idx],
                s=26,
                color=model_colors[model_idx],
                edgecolors='white',
                linewidths=0.5,
                zorder=5,
                alpha=0.95,
            )

# --- Add absolute value labels standing on the x-axis ---
y_label_pos = 0.02 * np.nanmax(MMM_abs + STD_abs)  # Small offset above y=0
for reg_idx in range(nregs_abs):
    for exp_idx in range(nexp_to_plot):
        if reg_idx == 0:
            x_pos = x1_exp0 if exp_idx == 0 else x1_exp_chosen
        else:
            x_pos = x2_exp0 if exp_idx == 0 else x2_exp_chosen
        
        for v in range(nvars):
            val = MMM_abs[reg_idx][exp_idx][v]
            
            if np.isfinite(val):
                val_text = f'{val:.1f}'
                
                axC_abs.text(
                    x_pos[v],
                    y_label_pos,
                    val_text,
                    ha='center',
                    va='bottom',
                    fontsize=8,
                    bbox=dict(
                        boxstyle='round,pad=0.3',
                        facecolor='white',
                        alpha=0.75,
                        edgecolor='none'
                    ),
                    zorder=10
                )

bar_legend = axC_abs.legend(fontsize=9, loc='upper left')

model_handles = [
    Line2D(
        [0], [0],
        marker='o',
        linestyle='None',
        markerfacecolor=modelcolors[m_idx],
        markeredgecolor='white',
        markersize=7,
        label=models[m_idx]
    )
    for m_idx in range(nmodels)
]

# --- Add % difference above each experiment pair ---
# Percent difference is defined as (chosenexp - ssp370) / ssp370 * 100
MMM_abs = np.array(MMM_abs)
STD_abs = np.array(STD_abs)
label_offset = 0.04 * np.nanmax(MMM_abs + STD_abs)

r=-1
pvalues_bars=np.full((nregs_abs,nvars),np.nan)
for reg_idx in range(nregs_abs):
    r=r+1
    for v in range(0, nvars):
        base = MMM_abs[reg_idx, 0, v]
        case = MMM_abs[reg_idx, 1, v]
        if np.isfinite(base) and base != 0:
            pct_diff = 100.0 * (case - base) / base
            pct_text = f'{pct_diff:+.1f}%'
        else:
            pct_text = 'nan'

        if reg_idx == 0:
            x_left = x1_exp0[v]
            x_right = x1_exp_chosen[v]
        else:
            x_left = x2_exp0[v]
            x_right = x2_exp_chosen[v]
        x_mid = 0.5 * (x_left + x_right)

        y_top = np.nanmax([
            MMM_abs[reg_idx, 0, v] + STD_abs[reg_idx, 0, v],
            MMM_abs[reg_idx, 1, v] + STD_abs[reg_idx, 1, v]
        ])

        # Statistical significance across model means for the near-term period.
        base_models = np.nanmean(alldata_reg[reg, v, 0, :, :,20:],axis=2).flatten()#PER_MODEL_abs[reg_idx][0][v, :]
        case_models = np.nanmean(alldata_reg[reg, v, chosenexp_abs, :, :,20:],axis=2).flatten()#PER_MODEL_abs[reg_idx][1][v, :]
        diff_models = alldatadiff_reg[reg,v,chosenexp_abs-1,:,:].flatten() #diffexp=chosenexp_abs-1 because alldatadiff_reg doesn't have the ssp370 experiment, only the differences
        valid = np.isfinite(base_models) & np.isfinite(case_models)
        valid_diff = np.isfinite(diff_models)
        is_signif = False
        pval = np.nan
        mean_change = np.nan
        if np.sum(valid) >= 3:
            mean_change = np.nanmean(case_models[valid] - base_models[valid])
            #mean_diff = np.nanmean(diff_models[valid_diff])
            #_, pval = ttest_ind(base_models[valid], case_models[valid], equal_var=False, nan_policy='omit')
            _, pval = ttest_ind(diff_models[valid_diff], np.zeros_like(diff_models[valid_diff]), equal_var=False, nan_policy='omit')
            is_signif = (pval < 0.05)
        pvalues_bars[r,v]=pval
        if np.isfinite(pval):
            print(
                f"ABS-PAIR TEST | region={region_names_abs[reg_idx]} | var={variables[v]} | "
                f"mean_change={mean_change:.3f} | p={pval:.4f} | n={np.sum(valid)}"
            )
        else:
            print(
                f"ABS-PAIR TEST | region={region_names_abs[reg_idx]} | var={variables[v]} | "
                f"mean_change=nan | p=nan | n={np.sum(valid)} (too few valid models)"
            )

        axC_abs.text(
            x_mid,
            y_top + label_offset,
            pct_text,
            ha='center',
            va='bottom',
            fontsize=10,
            fontweight='bold' if is_signif else 'normal',
            color='black'
        )

# --- Formatting ---
variablenames_abs = variables#['txx [°C]', 'tx90p [%]', 'wsdi [days]', 'rx5day [mm/day]', 'rx1day [mm/day]']
axC_abs.set_xticks(x)
axC_abs.set_xticklabels(variablenames_abs, fontsize=11)
axC_abs.set_ylabel('Absolute value (2035–2049 mean)', fontsize=12)
axC_abs.set_title(f'Near-term extremes: {experiments[0]} vs {experiments[chosenexp_abs]}', fontsize=13)
axC_abs.add_artist(bar_legend)
axC_abs.legend(handles=model_handles, title='Model values', fontsize=8, ncol=2,
               loc='upper right', bbox_to_anchor=(1.02, 1.0))
axC_abs.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('FIG_futureExtremes_absoluteValues_' + experiments[chosenexp_abs] + '_v8.png', dpi=400, bbox_inches='tight')
#--------------end absolute values barplot figure-------------------------





#------------------------Start of map figure----------------------------
chosenexp = 1
hatchlim = 0.7
hatch_method = 'signdisagree'  # keep both options: 'signif' or 'signdisagree'

units_map = {
    'txx': '[°C]',
    'tx90p': '[%]',
    'wsdi': '[days]',
    'txn': '[°C]',
    'rx5day': '[mm/day]',
    'rx1day': '[mm/day]'
}
thevmax = [0.8, 6, 12, 10,0.8, 11]  # txx, tx90p, wsdi, rx5day, rx1day
thevmax = [1.25, 12, 40, 1.2, 17,11]  # ['txx', 'tx90p', 'wsdi', 'txn', 'rx5day','rx1day']
ncols = 3
nrows = int(np.ceil(nvars / ncols))
fig, axes = plt.subplots(
    nrows,
    ncols,
    figsize=(5.2 * ncols, 4.5 * nrows),
    subplot_kw={'projection': ccrs.PlateCarree()}
)
axes = np.atleast_1d(axes).ravel()

# Define data for hiAOD contouring once
#contour_arr = np.nan_to_num(hiAODmask, nan=0.0)
contour_arr = np.nan_to_num(IGPmask, nan=0.0)

for chosenvar in range(0, nvars):
    ax = axes[chosenvar]
    ax.coastlines()
    ax.add_feature(cfeature.BORDERS.with_scale('50m'), edgecolor='0.35', linewidth=0.7, zorder=3)
    ax.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='white', edgecolor='none', zorder=0)

    # --- Compute significant change mask ---
    #alldatadiffAVG_MMM = np.nanmean(alldatadiff[chosenvar, chosenexp, :,:, :, :], axis=0) #avg over all models
    pvalues = np.full((nmodels, nlat, nlon), np.nan)
    pvalues_MMM = np.full((nlat, nlon), np.nan)
    for la in range(0, nlat):
        for lo in range(0, nlon):
            #for m in range(0, nmodels):
            #    sample_chosen = alldata[chosenvar, chosenexp, m, 20:, la, lo]
            #    sample_baseline = alldata[chosenvar, 0, m, 20:, la, lo]
            #    valid_mask = np.isfinite(sample_chosen) & np.isfinite(sample_baseline)
            #    if np.sum(valid_mask) > 5:
            #        tstat, pval = ttest_ind(sample_chosen[valid_mask], sample_baseline[valid_mask], equal_var=False, nan_policy='omit')
            #        pvalues[m, la, lo] = pval

            #alldata=np.empty((nvars,nexp,nmodels,nens,nyears,nlat,nlon))
            sample_chosen = np.nanmean(alldata[chosenvar, chosenexp, :,:, 20:, la, lo],axis=2).flatten() #15 year-mean (2035-2049)
            sample_baseline = np.nanmean(alldata[chosenvar, 0, :,:, 20:, la, lo], axis=2).flatten() #15 year-mean (2035-2049)
            sample_diffs = alldatadiff[chosenvar,chosenexp-1,:,:, la, lo].flatten() #diffexp=chosenexp_abs-1 because alldatadiff_reg doesn't have the ssp370 experiment, only the differences
            valid_mask = np.isfinite(sample_chosen) & np.isfinite(sample_baseline)
            validdiff_mask = np.isfinite(sample_diffs)
            if np.sum(valid_mask) > 5:
                #tstat, pval = ttest_ind(sample_chosen[valid_mask], sample_baseline[valid_mask], equal_var=False, nan_policy='omit')
                tstat, pval = ttest_ind(sample_diffs[validdiff_mask], np.zeros_like(sample_diffs[validdiff_mask]), equal_var=False, nan_policy='omit')
                #pvalues[m, la, lo] = pval
            pvalues_MMM[la, lo] = pval
    hatch_arr_signif = np.where(pvalues_MMM >= 0.05, 1.0, np.nan)  # hatch where not significant across models

    # --- Compute 70% sign agreement mask ---
    #alldatadiff=np.full((nvars,ndiffexp,nmodels,nens,nlat,nlon),np.nan)
    #data = np.nanmean(alldatadiff[chosenvar, chosenexp, :, :, :,:], axis=1)   #ensemble mean (models, lat, lon)
    if doabsdiff: data = np.nanmean(np.nanmean(alldata[chosenvar,chosenexp,:,:,20:,:,:], axis=1),axis=1) - np.nanmean(np.nanmean(alldata[chosenvar,0,:,:,20:,:,:], axis=1),axis=1)
    if doreldiff: data = ((np.nanmean(np.nanmean(alldata[chosenvar,chosenexp,:,:,20:,:,:], axis=1),axis=1) - np.nanmean(np.nanmean(alldata[chosenvar,0,:,:,20:,:,:], axis=1),axis=1))*100.)/np.nanmean(np.nanmean(alldata[chosenvar,0,:,:,20:,:,:], axis=1),axis=1)
    pos_count = np.sum(data > 0, axis=0)
    neg_count = np.sum(data < 0, axis=0)
    valid_count = np.sum(~np.isnan(data), axis=0)
    frac_agree = np.full_like(valid_count, np.nan, dtype=float)
    np.divide(np.maximum(pos_count, neg_count), valid_count, out=frac_agree, where=valid_count > 0)
    min_valid_models = 3
    has_enough_models = valid_count >= min_valid_models
    sign_agreement_mask = (frac_agree >= hatchlim) & has_enough_models
    sign_disagreement_mask = (frac_agree < hatchlim) & has_enough_models
    # Hatch only where there is enough data and models disagree on sign.
    hatch_arr_signdisagree = np.where(sign_disagreement_mask, 1.0, np.nan)


    alldatadiffAVG_MMM = np.nanmean(data, axis=0) #avg over all models and ensembles

    thecolormap = 'RdBu_r'
    if variables[chosenvar] == 'rx1day' or variables[chosenvar] == 'rx5day':
        thecolormap = 'RdBu'

    pC = ax.pcolormesh(
        target_lons,
        target_lats,
        alldatadiffAVG_MMM,
        transform=ccrs.PlateCarree(),
        cmap=thecolormap,
        vmin=-thevmax[chosenvar],
        vmax=thevmax[chosenvar]
    )
    cs_signif = ax.contourf(
        target_lons,
        target_lats,
        hatch_arr_signif,
        levels=[0.5, 1.5],
        hatches=['///'],
        #hatches=['..'],
        colors='none',
        transform=ccrs.PlateCarree()
    )
    cs_signdisagree = ax.contourf(
        target_lons,
        target_lats,
        hatch_arr_signdisagree,
        levels=[0.5, 1.5],
        hatches=['\\\\\\'],
        colors='none',
        transform=ccrs.PlateCarree()
    )

    #ax.contour(target_lons,target_lats,contour_arr,levels=[0.5],colors='white',linewidths=2.5,transform=ccrs.PlateCarree(),zorder=10)
    with plt.rc_context({'hatch.color': 'white', 'hatch.linewidth': 1.2}):
        ax.contourf(target_lons, target_lats, contour_arr,levels=[0.5, 1.5],colors='none',hatches=['..'],transform=ccrs.PlateCarree(),zorder=10)

    ax.set_title('2035-2049 change in ' + variables[chosenvar]+' '+units_map.get(variables[chosenvar], '[unit]'), fontsize=12)
    ax.set_extent([62, 95, 5, 37], crs=ccrs.PlateCarree())
    #ax.set_extent([-20,60,-35,35], crs=ccrs.PlateCarree())

    cbar = fig.colorbar(pC, ax=ax, orientation='vertical', fraction=0.046, pad=0.04, extend='both')
    #cbar.set_label(units_map.get(variables[chosenvar], '[unit]'))

for i in range(nvars, len(axes)):
    axes[i].set_visible(False)



fig.suptitle('Near-term extremes due to South Asian aerosol mitigation', fontsize=14)
plt.subplots_adjust(wspace=0.20, hspace=0.25, top=0.92)
#with plt.rc_context({'hatch.linewidth': 1.5}):
if doabsdiff: plt.savefig('FIG4_futureExtremes_RAMIP_v8_abs.png')
if doreldiff: plt.savefig('FIG4_futureExtremes_RAMIP_v8_rel.png')


#----------------------------End of map figure----------------------------



#stop



#---------------Start barplot diff figure-----------------------------------

# ---- Separate figure: one narrow panel per variable, each with its own y-axis ----
npvars = 4  # number of variables to plot (first npvars from variables list)
chosenexp_bar = 1  # 0: ssp370-126aer minus ssp370, 1: ssp370-sas126aer minus ssp370
chosenregs = [1, 2]  # IND, IND_hiAOD
region_names = [regions[chosenregs[0]], regions[chosenregs[1]]]
region_names = ['South Asia\n(all)', 'South Asia\n(IGP region)']

colors = ['olive', 'olive']
hatches = [None, '..']
edge_colors = ['black', 'white']

units_by_var = {
    'txx': '[°C]',
    'tx90p': '[%]',
    'wsdi': '[days]',
    'tr': '[days]',
    'txn': '[°C]',
    'tn90p': '[%]',
    'rx5day': '[mm/day]',
    'rx1day': '[mm/day]'
}

# --- Compute stats from model x ensemble distributions (first npvars variables) ---
MMM = []
STD = []
REG_MODEL = []
for reg in chosenregs:
    # alldatadiff_reg: (nregions, nvars, ndiffexp, nmodels, nens)
    reg_data = np.nanmean(alldatadiff_reg[reg, :npvars, chosenexp_bar, :, :], axis=2)  # (npvars, nmodels)
    REG_MODEL.append(reg_data)
    MMM.append(np.nanmean(reg_data, axis=1))   # (npvars,)
    STD.append(np.nanstd(reg_data, axis=1))

MMM = np.array(MMM)  # (2, npvars)
STD = np.array(STD)

# Two bars per panel: x positions centred at 0 and 1
barwidth = 0.7
x_r1 = 0.0  # region 1 bar x
x_r2 = 1.0  # region 2 bar x
dot_offsets = np.linspace(-0.30 * barwidth, 0.30 * barwidth, nmodels)

# Narrow panels: width proportional to npvars, tall enough for dots
panel_w = 1.8   # inches per panel
fig_diff, axes_diff = plt.subplots(
    1, npvars,
    figsize=(panel_w * npvars + 2, 4.3),
    sharey=False
)
if npvars == 1:
    axes_diff = [axes_diff]

#pvalues_bars=np.full((nregs_abs,nvars),np.nan)
for vi in range(npvars):
    ax = axes_diff[vi]
    varname = variables[vi]
    unit = units_by_var.get(varname, '')

    if pvalues_bars[0,vi] < 0.05: linewidth_r1 = 2.0
    else: linewidth_r1 = 1.0
    if pvalues_bars[1,vi] < 0.05: linewidth_r2 = 2.0
    else: linewidth_r2 = 1.0
    linewidth_r1=1.0
    linewidth_r2=1.0
    # --- Bars ---
    
    ax.bar(x_r1, MMM[0][vi], yerr=STD[0][vi], capsize=5, width=barwidth,
           color=colors[0], edgecolor=edge_colors[0], hatch=hatches[0],
           label=region_names[0] if vi == 0 else None, linewidth=linewidth_r1, zorder=2)
    ax.bar(x_r2, MMM[1][vi], yerr=STD[1][vi], capsize=5, width=barwidth,
           color=colors[1], edgecolor=edge_colors[1], hatch=hatches[1],
           label=region_names[1] if vi == 0 else None, linewidth=linewidth_r2, zorder=2)

    # --- Model dots ---
    for m in range(nmodels):
        val_r1 = REG_MODEL[0][vi, m]
        if np.isfinite(val_r1):
            ax.scatter(x_r1 + dot_offsets[m], val_r1,
                       s=26, color=modelcolors[m], edgecolors='white',
                       linewidths=0.4, zorder=4, alpha=0.95)
        val_r2 = REG_MODEL[1][vi, m]
        if np.isfinite(val_r2):
            ax.scatter(x_r2 + dot_offsets[m], val_r2,
                       s=26, color=modelcolors[m], edgecolors='white',
                       linewidths=0.4, zorder=4, alpha=0.95)

    # --- Zero line ---
    ax.axhline(0, color='black', linewidth=0.7, linestyle='--', zorder=1)

    # --- Formatting ---
    ax.set_title(f'$\\Delta$ {varname} {unit}', fontsize=10)
    ax.set_xticks([x_r1, x_r2])
    ax.set_xticklabels([region_names[0], region_names[1]], fontsize=6)
    ax.grid(axis='y', alpha=0.3)
    ax.set_xlim(-0.65, 1.65)
    #if vi == 0:
    #    if doabsdiff: ax.set_ylabel('Difference in 2035–2049 mean', fontsize=9)
    #    if doreldiff: ax.set_ylabel('Difference in 2035–2049 mean (%)', fontsize=9)

# --- Model legend on the right of the last panel ---
model_handles = [
    Line2D([0], [0], marker='o', linestyle='None',
           markerfacecolor=modelcolors[m], markeredgecolor='white',
           markersize=7, label=models[m])
    for m in range(nmodels)
]
axes_diff[-1].legend(
    handles=model_handles,
    fontsize=8,
    title_fontsize=9,
    loc='upper left',
    bbox_to_anchor=(1.02, 1.0),
    frameon=True
)

#fig_diff.suptitle(
#    f"Near-term extremes: {experiments[chosenexp_bar + 1]} minus {experiments[0]}",
#    fontsize=12, y=1.01
#)
plt.tight_layout()
if doabsdiff: plt.savefig('FIG4_futureExtremeDiffs_barplot_v8_abs.png', dpi=400, bbox_inches='tight')
if doreldiff: plt.savefig('FIG4_futureExtremeDiffs_barplot_v8_rel.png', dpi=400, bbox_inches='tight')
plt.close(fig_diff)




#------------Scatterplot ERF vs txx diff
"""
ERF data:
CESM2	5.16
CNRM-ESM2-1	4.76
EC-Earth3-AerChem	3.9
MRI-ESM2-0	3.15
NorESM2-LM	2.54
UKESM1-0-LL	5.34
MIROC6	2.61
GFDL-SPEAR_LO	5
GISS-E2-1-G	2.6
CanESM5-1	5.62

rsds data:
rsds=[9.17694769,         nan,  5.2284646 ,  9.77058844,  6.89386426, 4.91676581,  5.0542829 ,  9.87158575,  5.40291473, 11.69361796]
models=['CanESM5-1', 'CESM2', 'CNRM-ESM2-1', 'EC-Earth3-AerChem', 'SPEAR', 'GISS-E2-1-G', 'MIROC6', 'MRI-ESM2-0', 'NorESM2-LM', 'UKESM1-0-LL']
"""
rsds=[9.17694769, np.nan,  5.2284646 ,  9.77058844,  6.89386426, 4.91676581,  5.0542829 ,  9.87158575,  5.40291473, 11.69361796]

# ERF values keyed by model name (matching models array names)
erf_dict = {
    'CanESM5-1':        5.62,
    'CESM2':            5.16,
    'CNRM-ESM2-1':      4.76,
    'EC-Earth3-AerChem':3.9,
    'SPEAR':            5.0,
    'GISS':             2.6,
    'MIROC':            2.61,
    'MRI-ESM2-0':       3.15,
    'NorESM2-LM':       2.54,
    'UKESM1-0-LL':      5.34,
}
erf_sorted = np.array([erf_dict[m] for m in models])  # ordered as models array

reg = 1          # South Asia
var = 0          # txx
chosenexp_bar = 1  # ssp370-sas126aer
#np.full((nregions,nvars,ndiffexp,nmodels,nens),np.nan) 
txxdata = np.nanmean(alldatadiff_reg[reg, var, chosenexp_bar, :, :], axis=1)  # (nmodels)

#plotdata=erf_sorted
#plotdatatitle='ERF (W m$^{-2}$)'
plotdata=rsds
plotdatatitle='RSDS (W m$^{-2}$)'

fig_scat, ax_scat = plt.subplots(figsize=(5, 4))
for m in range(nmodels):
    if not np.isnan(txxdata[m]):
        ax_scat.scatter(plotdata[m], txxdata[m],
                        color=modelcolors[m], s=60, zorder=3,
                        label=models[m])

# Add a linear regression line (excluding NaN models)
plotdata = np.array(plotdata, dtype=float)
valid = ~np.isnan(txxdata) & ~np.isnan(plotdata)
if np.sum(valid) > 1:
    coeffs = np.polyfit(plotdata[valid], txxdata[valid], 1)
    x_fit = np.linspace(plotdata[valid].min(), plotdata[valid].max(), 100)
    ax_scat.plot(x_fit, np.polyval(coeffs, x_fit), 'k--', linewidth=1)

ax_scat.set_xlabel(plotdatatitle, fontsize=11)
ax_scat.set_ylabel('TXx change (°C)', fontsize=11)
ax_scat.set_title('South Asia \n(ssp370-sas126aer minus ssp370)', fontsize=10)
ax_scat.legend(fontsize=7, bbox_to_anchor=(1.02, 1.0), loc='upper left', frameon=True)
plt.tight_layout()
if plotdatatitle[0:4]=='ERF': 
    plt.savefig('FIG4_scatter_ERF_vs_txx_SouthAsia.png', dpi=400, bbox_inches='tight')
elif plotdatatitle[0:4]=='RSDS':
    plt.savefig('FIG4_scatter_RSDS_vs_txx_SouthAsia.png', dpi=400, bbox_inches='tight')
plt.close(fig_scat)

stop



#------------------Fig of maps of ssp370 and ssp370-sas126aer trends------------------

#A many-panel figure with maps over South Asia in the three experiments, for the variable tx90p
#Each map is to show the linear trend over the full period
#For simplicity, just do this for the model mean
#alldata=np.empty((nvars,nexp,nmodels,nyears,nlat,nlon)) #save data for 2015-2049
# Compute trends for all variables across all experiments and models
#experiments=['ssp370','ssp370-126aer','ssp370-sas126aer']
chosenexpind=[0,2]
#all_model_trends = np.full((npvars, len(chosenexpind), nmodels, nlat, nlon), np.nan)
MMM_trends = np.full((npvars, len(chosenexpind), nlat, nlon), np.nan)  # model mean trends
MMM_pvals = np.full((npvars, len(chosenexpind), nlat, nlon), np.nan)  # model mean trends
for v in range(0, npvars):
    for ex_idx, ex in enumerate(chosenexpind):
        #for m in range(0, nmodels):
        #    for i in range(0, nlat):
        #        for j in range(0, nlon):
        #            y = np.nanmean(alldata[v, ex, m, :, :,i, j],axis=0) #ensemble mean, alldata=np.full((nvars,nexp,nmodels,nens,nyears,nlat,nlon),np.nan) #save data for 2015-2049
        #            x = years
        #            indices = ~np.isnan(y)
        #            if np.sum(indices) > 5:
        #                trend = np.polyfit(x[indices], y[indices], 1)
        #                all_model_trends[v, ex_idx, m, i, j] = trend[0] * 10  # trend per decade
        for i in range(0, nlat):
            for j in range(0, nlon):
                y = np.nanmean(np.nanmean(alldata[v, ex, :, :,:, i, j], axis=0), axis=0) #model mean (avg over models and ensembles)
                x = years
                indices = ~np.isnan(y)
                if np.sum(indices) > 5:
                    trend = np.polyfit(x[indices], y[indices], 1)
                    MMM_trends[v, ex_idx, i, j] = trend[0] * 10  # trend per decade
                    MMM_pvals[v, ex_idx, i, j] = trend[1]  # p-value of the trend

#all_trends = np.nanmean(all_model_trends, axis=2)  # (nvars, nexp, nlat, nlon), MMM trends


""""
#alldata_reg=np.empty((nregions,nvars,nexp,nmodels,nens,nyears)) #LAND ONLY!
chosenreg=0 #IND, which has the most significant changes and is the focus of the paper
reg_trends = np.full((npvars, len(chosenexpind), nmodels), np.nan)  # model mean trends
regMMM_trends = np.full((npvars, len(chosenexpind)), np.nan)  # model mean trends
regSTD_trends = np.full((npvars, len(chosenexpind)), np.nan)  # model mean trends
#reg_pvals = np.full((npvars, len(chosenexpind), nmodels), np.nan)  # model mean trends
for v in range(0, npvars):
    for ex_idx, ex in enumerate(chosenexpind):
        for m in range(0, nmodels):
            y = np.nanmean(alldata_reg[chosenreg, v, ex, m, :, :], axis=0) #alldata_reg=np.empty((nregions,nvars,nexp,nmodels,nens,nyears)) #LAND ONLY! #ensemble mean for the region, alldata_reg[reg, v, ex, m, :, :], axis=0
            x = years
            indices = ~np.isnan(y)
            if np.sum(indices) > 5:
                trend = np.polyfit(x[indices], y[indices], 1)
                reg_trends[v, ex_idx, m] = trend[0] * 10  # trend per decade
                #reg_pvals[v, ex_idx, m] = trend[1]  # p-value of the trend
        regMMM_trends[v, ex_idx] = np.nanmean(reg_trends[v, ex_idx, :])  # model mean trend for the region
        regSTD_trends[v, ex_idx] = np.nanstd(reg_trends[v, ex_idx, :])  # model std of trends for the region
"""

# Define variable-specific color scale ranges
var_vlims = [0.5, 6, 18, 0.5]  # txx, tx90p, wsdi, rx5day, rx1day
#units = ['[°C/decade]', '[%/decade]', '[days/decade]', '[(mm/day)/decade]', '[(mm/day)/decade]']
# Build a multi-row figure: nvars rows × 3 columns (one row per variable, one column per experiment)
fig_tr, axes_tr = plt.subplots(
    npvars,
    len(chosenexpind),
    figsize=(5 * len(chosenexpind), 4 * npvars),
    subplot_kw={'projection': ccrs.PlateCarree()}
)
units_by_var = {
    'txx': '[°C/decade]',
    'tx90p': '[%/decade]',
    'wsdi': '[days/decade]',
    'tr': '[days/decade]',
    'txn': '[°C/decade]',
    'tn90p': '[%/decade]',
    'rx5day': '[mm/day/decade]',
    'rx1day': '[mm/day/decade]'
}
for v in range(0, npvars):
    vlim = var_vlims[v]
    row_cmap = 'Blues' if variables[v][:2] == 'rx' else 'Reds' #Blue if precipitation variable, Red otherwise
    row_plot = None
    for ex_idx, ex in enumerate(chosenexpind):
        ax = axes_tr[v, ex_idx]
        ax.coastlines()
        ax.add_feature(cfeature.BORDERS.with_scale('50m'), edgecolor='0.35', linewidth=0.7, zorder=3)
        ax.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='white', edgecolor='none', zorder=0)

        # Stipple where MMM trend is statistically significant across models (p < 0.05).
        pvals = MMM_pvals[v, ex_idx, :, :]
        
        signif_mask = (pvals > 0.05)
        hatch_arr_signif = np.where(signif_mask, 1.0, np.nan)

        plotdata = MMM_trends[v, ex_idx, :, :] #MMM_trends = ((npvars, len(chosenexpind), nlat, nlon)) #np.clip(all_trends[v, ex_idx, :, :], 0, vlim)
        row_plot = ax.pcolormesh(
            target_lons,
            target_lats,
            plotdata,
            transform=ccrs.PlateCarree(),
            cmap=row_cmap,
            vmin=0,
            vmax=vlim
        )

        ax.contourf(
            target_lons,
            target_lats,
            hatch_arr_signif,
            levels=[0.5, 1.5],
            hatches=['..'],
            colors='none',
            transform=ccrs.PlateCarree()
        )

        ax.set_extent([65, 95, 5, 35], crs=ccrs.PlateCarree())
        
        # Title: variable name in first column, experiment name in all panels
        if ex_idx == 0:
            ax.set_title(f'{variables[v]} | {experiments[ex]}', fontsize=12, loc='left')
        else:
            ax.set_title(f'{experiments[ex]}', fontsize=12)

        #mean_trend = regMMM_trends[v, ex_idx]
        #std_trend = regSTD_trends[v, ex_idx]
        #if np.isfinite(mean_trend) and np.isfinite(std_trend):
        #    trend_text = f'Mean trend: {mean_trend:.2f} (±{std_trend:.2f})'
        #else:
        #    trend_text = 'Mean trend: nan (±nan)'
        #ax.text(
        #    0.98,
        #    0.98,
        #    trend_text,
        #    transform=ax.transAxes,
        #    ha='right',
        #    va='top',
        #    fontsize=9,
        #    bbox=dict(facecolor='white', alpha=0.75, edgecolor='none', boxstyle='round,pad=0.2')
        #)
    
    # Add one colorbar per row (per variable)
    if row_plot is not None:
        row_pos_left = axes_tr[v, 0].get_position()
        row_pos_right = axes_tr[v, -1].get_position()
        cax = fig_tr.add_axes([0.90, row_pos_left.y0, 0.015, row_pos_right.y1 - row_pos_left.y0])
        cbar_row = fig_tr.colorbar(row_plot, cax=cax, orientation='vertical', extend='max')
        cbar_row.set_label(label = units_by_var.get(variables[v]), fontsize=10)

    fig_tr.subplots_adjust(wspace=0.05, hspace=0.25, right=0.86)
fig_tr.savefig('FIGS4_futureExtremes_trends_allvars_' + str(nvars) + 'x3_v8.png', dpi=400, bbox_inches='tight')





stop




