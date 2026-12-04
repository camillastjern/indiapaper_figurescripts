

import glob
import fnmatch
import os
import numpy as np
from netCDF4 import Dataset
from func_makeRegion import func_makeRegion
import xarray as xr
#import xesmf as xe
import pandas as pd
import matplotlib.pyplot as plt
plt.switch_backend('agg')
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.util import add_cyclic_point
from matplotlib import cm
from matplotlib.cm import get_cmap
#import cartopy.crs as ccrs
from func_get_var import func_get_var
#from scipy.stats import ttest_ind
#import scipy.stats as stats
from sklearn.linear_model import LinearRegression
from matplotlib.colors import TwoSlopeNorm
import matplotlib.gridspec as gridspec
from scipy.stats import pearsonr, linregress




# Function to read SST data from a NetCDF file
def read_sst_data(file_path,sstname):
    with Dataset(file_path, 'r') as nc:
        sst = nc.variables[sstname][:]  # Assuming SST_cpl is the name of the variable
        return sst  # Returns a (years, lat, lon) array
# Function to read SST data from a NetCDF file
def read_data(file_path,varname):
    with Dataset(file_path, 'r') as nc:
        sst = nc.variables[varname][:]  # Assuming SST_cpl is the name of the variable
        return sst  # Returns a (years, lat, lon) array




regions=['GLB-LND','SAS-LND','50-70N-LND','30-50N-LND','10-30N-LND']#,'NHTROP-LND','EAS-LND']
regions=['GLB-LND','SAS-LND','50-70S-LND','30-50S-LND','10-30S-LND']#,'NHTROP-LND','EAS-LND']


doland=[1,1,1,1,1]

regcolors=['black','olive']
nregions=2
nallregions=len(regions)

datadir='/div/qbo/users/bjornhs/AnthroTemp/2023/'

datasets=['HadCRUT','GISTEMP','Berkeley Earth','NOAA']
files=['HadCRUT.5.0.2.0.analysis.anomalies.ensemble_mean_GFgrid.nc','gistemp1200_GHCNv4_ERSSTv5_GFgrid.nc','Land_and_Ocean_LatLong1_GFgrid.nc','NOAAGlobalTemp_v5.1.0_gridded_s185001_e202312_c20240108T150239_GFgrid.nc']
sstnames=['tas_mean','tempanomaly','temperature','anom']
colors=['black','blue','orange','red']
nfiles=len(files)

#Set time period that I want to plot
start_year=1975
end_year=2023
years = np.arange(start_year, end_year+1)
nyears=len(years)

modisfile='combined_MODIS_AOD_2004-2013and2014-2023means.nc' #varname is 'AOD_550_Combined' (time,lat,lon) - time is 2 periods, lon=360, lat=180
modisvarname='AOD_550_Combined'
aod=read_data(modisfile,modisvarname)
modis_lat=read_data(modisfile,'lat')
modis_lon=read_data(modisfile,'lon')


landfrac_path = datadir+'landfrac_GFgrid.nc'
latitudes=np.array(func_get_var(landfrac_path,'lat'))
longitudes=np.array(func_get_var(landfrac_path,'lon'))
nlat=len(latitudes)
nlon=len(longitudes)
latr = np.deg2rad(latitudes)
weights = np.cos(latr)

# Read land fraction data
with Dataset(landfrac_path, 'r') as nc:
    landfrac = np.squeeze(nc.variables['landfrac'][:])  # Assuming landfrac is the name of the variable
# Create ocean mask
landfrac=np.squeeze(np.array(func_get_var(landfrac_path,'landfrac')))#*0.0001)
landmask = landfrac == 1  # 0 means ocean, 1 means land
#landfrac[landfrac<0.7]=np.nan
landfrac[landfrac<1]=np.nan

# Calculate area for each cell (assuming uniform grid with 1° x 1° resolution)
R = 6371  # Radius of the Earth in kilometers
dLon = 1  # degree longitude spacing

# Calculate area of each grid cell (in square kilometers)
area = (np.pi / nlat) * (R**2) * dLon * (1e6) * np.cos(np.radians(latitudes))  # Area in m²: dLon * (pi/180) * R² * cos(latitude)
# Expand area to 2D shape (180, 360) to match ocean_mask
area_expanded = area[:, np.newaxis] * np.ones((1, nlon))  # Shape becomes (nlat, nlon)
land_area = area_expanded[landmask]  # Extract corresponding areas for ocean cells

sstAM_TS=np.empty((nyears,nfiles,nlat,nlon))
for f in range(0,nfiles):
    #sst_monthly = read_sst_data(datadir+files[f],sstnames[f]) # Read SST data from each file
    ds = xr.open_dataset(datadir + files[f], decode_times=True)

    if datasets[f] == 'Berkeley Earth':
        # Fractional year to total days since 1850-01-01
        years_since_1850 = ds.time.values - 1850
        days_since_1850 = years_since_1850 * 365.25  # Approximate days per year
        time_values = pd.to_datetime('1850-01-01') + pd.to_timedelta(days_since_1850, unit='D')
        ds['time'] = time_values

    # Ensure the time coordinate is correctly converted into datetime64
    if not np.issubdtype(ds.time.dtype, np.datetime64):
        ds['time'] = pd.to_datetime(ds.time.values, origin='unix', unit='D')
    ds=ds.sel(time=slice(str(start_year)+'-01-01',str(end_year)+'-12-31'))
    ds = ds[sstnames[f]]

    #if datasets[theds]=='Berkeley Earth': ds['time'] = pd.to_datetime(ds.time.values, origin='unix', unit='D')    
    if 'time' in ds.dims and ds.time.dt.year.size > 1:
        ds_ann = ds.groupby('time.year').mean('time')

    sstAM_TS[:,f,:,:]=np.squeeze(np.array(ds_ann))

sstAM_TS_OM=np.nanmean(sstAM_TS,axis=1) #np.empty((nyears,nlat,nlon))
#sstAM_TS_OM=np.squeeze(sstAM_TS[:,3,:,:]) #if just want to plot NOAA

regions_sst=np.empty((nallregions,nfiles,nyears))
regions_sst_OM=np.empty((nallregions,nyears))
for r in range(0,nallregions):
    if regions[r]=='GLB': reglim=[0,360,-90,90]
    if regions[r]=='GLB-LND': reglim=[0,360,-90,90] 
    if regions[r]=='SAS-LND': reglim=[65,95,5,35] 
    if regions[r]=='50-70N-LND': reglim=[0,360,50,70] 
    if regions[r]=='30-50N-LND': reglim=[0,360,30,50]
    if regions[r]=='10-30N-LND': reglim=[0,360,10,30]
    if regions[r]=='50-70S-LND': reglim=[0,360,-70,-50] 
    if regions[r]=='30-50S-LND': reglim=[0,360,-50,-30]
    if regions[r]=='10-30S-LND': reglim=[0,360,-30,-10]    
    if regions[r]=='NHTROP-LND': reglim=[0,360,5,35]  

    #lonidx,latidx=func_makeRegion(np.squeeze(longitudes),np.squeeze(latitudes),reglim)
    lon_min, lon_max, lat_min, lat_max = reglim # Longitude and latitude limits from reglim
    lonmin_index = np.searchsorted(longitudes, lon_min, side='left')   # index for lon_min
    lonmax_index = np.searchsorted(longitudes, lon_max, side='right')  # index for lon_max
    latmin_index = np.searchsorted(latitudes, lat_min, side='left')   # index for lat_min
    latmax_index = np.searchsorted(latitudes, lat_max, side='right')  # index for lat_max    
    #reglon=longitudes[lonidx]                        
    #reglat=latitudes[latidx]
    #regweights=weights[latidx]
    regweights=weights[latmin_index:latmax_index]

    #regavg_OM=np.zeros(nyears)
    #regavg=np.zeros(nfiles,nyears)
    for y in range(0,nyears):
        data = sstAM_TS_OM[y,:,:]
        if doland[r]: data=data*landfrac
        thedata_reg=data[latmin_index:latmax_index,lonmin_index:lonmax_index]
        var_zonavg=np.nanmean(thedata_reg,axis=1)
        indices = ~np.isnan(var_zonavg)
        regions_sst_OM[r,y]=np.average(var_zonavg[indices], weights=regweights[indices])
        for f in range(0,nfiles):
            data = sstAM_TS[y,f,:,:]
            if doland[r]: data=data*landfrac
            thedata_reg=data[latmin_index:latmax_index,lonmin_index:lonmax_index]
            var_zonavg=np.nanmean(thedata_reg,axis=1)
            indices = ~np.isnan(var_zonavg)
            regions_sst[r,f,y]=np.average(var_zonavg[indices], weights=regweights[indices])
 

regions_sst_trendlines_OM=np.empty((nallregions,nyears))
regions_sst_trends_OM=np.empty((nallregions))
regions_sst_signif_OM=np.empty((nallregions))
regions_sst_trendlines=np.empty((nallregions,nfiles,nyears))
regions_sst_trends=np.empty((nallregions,nfiles))
for r in range(0,nallregions):
    data=regions_sst_OM[r,:]
    indices = ~np.isnan(data)
    result = linregress(years[indices], data[indices])
    trend_slope = result.slope
    trend_intercept = result.intercept
    regions_sst_trendlines_OM[r,:] = trend_slope * years + trend_intercept
    regions_sst_trends_OM[r] = trend_slope * 10  # per decade
    regions_sst_signif_OM[r] = result.pvalue
    for f in range(0,nfiles):
        data=regions_sst[r,f,:]
        indices = ~np.isnan(data)
        trend=np.polyfit(years[indices],data[indices],1)
        regions_sst_trendlines[r,f,:] = np.polyval(trend, years[indices])
        #trend_per_decade = trend[0] * 10 #Calculate trend per decade (slope * 10)
        regions_sst_trends[r,f] = trend[0] * 10#nyears #Calculate trend over total period


#Calculate map of trends:
#sstAM_TS_OM=np.nanmean(sstAM_TS,axis=1) #np.empty((nyears,nlat,nlon))
nyr=10
map_perioddiffs_OM=np.empty((nlat,nlon))
map_trends_OM=np.empty((nlat,nlon))
map_signif_OM=np.empty((nlat,nlon))
map_perioddiffs=np.empty((nfiles,nlat,nlon))
map_trends=np.empty((nfiles,nlat,nlon))
map_signif=np.empty((nfiles,nlat,nlon))
for la in range(0,nlat):
    for lo in range(0,nlon):
        data=sstAM_TS_OM[:,la,lo]
        indices = ~np.isnan(data)
        if np.sum(indices) > 1:
            result = linregress(years[indices], data[indices])
            totaltrend = result.slope * 10  # per decade
            map_trends_OM[la,lo] = totaltrend
            map_signif_OM[la,lo] = result.pvalue
        else:
            map_trends_OM[la,lo] = np.nan
            map_signif_OM[la,lo] = np.nan

        dataP1=np.nanmean(sstAM_TS_OM[:nyr,la,lo])
        dataP2=np.nanmean(sstAM_TS_OM[-nyr:,la,lo])
        map_perioddiffs_OM[la,lo]=dataP2-dataP1

        for f in range(0,nfiles):
            data=sstAM_TS[:,f,la,lo]
            indices = ~np.isnan(data)
            if np.sum(indices) > 1:
                result = linregress(years[indices], data[indices])
                map_trends[f,la,lo] = result.slope * 10  # per decade
                map_signif[f,la,lo] = result.pvalue
            else:
                map_trends[f,la,lo] = np.nan
                map_signif[f,la,lo] = np.nan

            dataP1=np.nanmean(sstAM_TS[:nyr,f,la,lo])
            dataP2=np.nanmean(sstAM_TS[-nyr:,f,la,lo])
            map_perioddiffs[f,la,lo]=dataP2-dataP1


#Calculate map of trends in obs-mean temp and aod for the period with AOD-data
AOD_2004to2023=np.load('AOD_MODIS_2004-2023_annual.npy')
startyear=28 #2003
yrs=np.linspace(1,(2023-2003+1),(2023-2003+1))
map_trends_tempaod=np.full((nlat,nlon,2),np.nan) #1 is temp, 2 is aod
map_signif_tempaod=np.full((nfiles,nlat,nlon),np.nan)
map_signif_tempaod_OM=np.full((nlat,nlon),np.nan)
map_signif_aod=np.full((nlat,nlon),np.nan)
for la in range(0,nlat):
    for lo in range(0,nlon):
        data=sstAM_TS_OM[startyear:,la,lo] #should now be 2004-2023
        indices = ~np.isnan(data)
        if np.sum(indices)>0:
            trend=np.polyfit(yrs[indices],data[indices],1)
            totaltrend=trend[0] * 10#nyears
            map_trends_tempaod[la,lo,0]=totaltrend
        if np.sum(indices)>1:
            result = linregress(yrs[indices], data[indices])
            map_signif_tempaod_OM[la,lo] = result.pvalue
        data=AOD_2004to2023[:,la,lo]
        indices = ~np.isnan(data)
        if np.sum(indices)>0:
            trend=np.polyfit(yrs[indices],data[indices],1)
            totaltrend=trend[0] * 10#nyears
            map_trends_tempaod[la,lo,1]=totaltrend
        if np.sum(indices)>1:
            result = linregress(yrs[indices], data[indices])
            map_signif_aod[la,lo] = result.pvalue

        for f in range(0,nfiles):
            data = sstAM_TS[startyear:,f,la,lo]
            indices = ~np.isnan(data)
            if np.sum(indices) > 1:
                result = linregress(yrs[indices], data[indices])
                map_signif_tempaod[f,la,lo] = result.pvalue

#Add code to calculate area weighted global mean trends, as well
#as trends for South Asia and for just India. All land-only means.
for v in range(0, 2):  # 0 for temperature, 1 for AOD
    # Global land-only mean
    global_mask = landmask
    global_mean_trend = np.nanmean(map_trends_tempaod[:, :, v][global_mask])
    print(f"Global land-only mean trend for {'temperature' if v==0 else 'AOD'}: {global_mean_trend}")

    # South Asia mean (65-95E, 5-35N)
    sa_mask = (
        (longitudes >= 65) & (longitudes <= 95)
    )[None, :] & (
        (latitudes >= 5) & (latitudes <= 35)
    )[:, None] & landmask
    sa_mean_trend = np.nanmean(map_trends_tempaod[:, :, v][sa_mask])
    print(f"South Asia land-only mean trend for {'temperature' if v==0 else 'AOD'}: {sa_mean_trend}")

    # India mean (68-87E, 8-32N)
    india_mask = (
        (longitudes >= 68) & (longitudes <= 87)
    )[None, :] & (
        (latitudes >= 8) & (latitudes <= 32)
    )[:, None] & landmask
    india_mean_trend = np.nanmean(map_trends_tempaod[:, :, v][india_mask])
    print(f"India land-only mean trend for {'temperature' if v==0 else 'AOD'}: {india_mean_trend}") 



#-----------Calculate 1975-2014 trends for comparison to CMIP6!------------
doread=0
if doread==1:
    yearsCMIP=years[0:40]
    for r in range(0,nallregions):
        alltrends=np.empty((nfiles))
        for f in range(0,nfiles):
            data=regions_sst[r,f,0:40]
            indices = ~np.isnan(data)
            trend=np.polyfit(yearsCMIP[indices],data[indices],1)
            #trend_per_decade = trend[0] * 10 #Calculate trend per decade (slope * 10)
            #regions_sst_trends_CMIP[r,f] = trend[0] * 10#nyears #Calculate trend over total period
            alltrends[f]=trend[0] * 10#nyears #Calculate trend per decade
            np.save('warmingtrend_4obs_1975-2014_'+regions[r]+'.npy',alltrends)



fig = plt.figure(figsize=(14, 10), constrained_layout=True)
gs = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[1.2, 1])  # top row taller
# panel a (line plot)
axA = fig.add_subplot(gs[0, :])  
# panel b (global map)
axB = fig.add_subplot(gs[1, 0], projection=ccrs.PlateCarree())
# panel c and d (Asia zoom-ins)
axC = fig.add_subplot(gs[1, 1], projection=ccrs.PlateCarree())
axD = fig.add_subplot(gs[1, 2], projection=ccrs.PlateCarree())


# Read land fraction data
with Dataset(landfrac_path, 'r') as nc:
    landfrac = np.squeeze(nc.variables['landfrac'][:])  # Assuming landfrac is the name of the variable
# Create ocean mask
landfrac=np.squeeze(np.array(func_get_var(landfrac_path,'landfrac')))#*0.0001)
landmask = landfrac > 0  # treat any non-zero land fraction as land for hatching mask
landfrac[landfrac<0.1]=np.nan
#landfrac[landfrac<1]=np.nan

fig = plt.figure(figsize=(14, 10))

# ---- Panel A: time series (top-left)
axA = fig.add_subplot(2, 2, 1)
#regions = ['Global land', 'India']
regions = ['Global land', 'South Asia']
linethick = [1, 2]
for r in range(nregions):
    trend_min = np.nanmin(regions_sst_trends[r, :])
    trend_max = np.nanmax(regions_sst_trends[r, :])
    label = f"{regions[r]}, trend: {regions_sst_trends_OM[r]:.2f} [{trend_min:.2f}, {trend_max:.2f}] °C/dec"
    axA.plot(years, regions_sst_OM[r, :], regcolors[r], linewidth=linethick[r], label=label)
    axA.plot(years, regions_sst_trendlines_OM[r, :], regcolors[r], linestyle='dashed')
axA.set_title('(a) Mean (of 4 datasets) observed temp. anomaly')
axA.legend(fontsize=12)
axA.grid(True)
axA.set_xlabel('Year',fontsize=12)
axA.set_ylabel('Temperature anomaly (°C)',fontsize=12)

# ---- Panel B: global map
axB = fig.add_subplot(2, 2, 2, projection=ccrs.PlateCarree())
axB.coastlines()
axB.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='white', edgecolor='none', zorder=0)

# Keep underlying panel-b trend map as before; only apply land filtering to hatching.
map_trends_plot, longitudes_cyclic = add_cyclic_point(map_trends_OM * landfrac, coord=longitudes)
map_signif_OM_land = np.where(landmask, map_signif_OM, np.nan)
map_signif_plot, _ = add_cyclic_point(map_signif_OM_land, coord=longitudes)
pB = axB.pcolormesh(longitudes_cyclic, latitudes, map_trends_plot,
                    transform=ccrs.PlateCarree(), cmap='RdBu_r', vmin=-0.32, vmax=0.32, shading='auto')
# Add hatching where obs-mean trends are non-significant (p > 0.05), land only.
insignif_mask = np.ma.masked_invalid(map_signif_plot)
insignif_mask = np.ma.masked_where(insignif_mask <= 0.05, insignif_mask)
axB.contourf(longitudes_cyclic, latitudes, insignif_mask, levels=[0.05, 1.0],
             hatches=['..'], colors='none', transform=ccrs.PlateCarree())
axB.set_extent([-180, 180, -90, 90], crs=ccrs.PlateCarree())
axB.set_title(f'(b) 1975-2023 temperature trend')
axB.set_aspect('auto')
cbarB = fig.colorbar(pB, ax=axB, orientation='vertical', fraction=0.046, pad=0.04, extend='both')
cbarB.set_label('[°C/dec]')
#pos = axB.get_position()
#axB.set_position([pos.x0, pos.y0 - 0.03, pos.width, pos.height * 2])

# ---- Panel C: temp trend zoom (Asia)
axC = fig.add_subplot(2, 2, 3, projection=ccrs.PlateCarree())
axC.coastlines()
axC.add_feature(cfeature.BORDERS.with_scale('50m'), edgecolor='0.35', linewidth=0.7, zorder=3)
axC.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='white', edgecolor='none', zorder=0)
pC = axC.pcolormesh(longitudes, latitudes, map_trends_tempaod[:, :, 0]*landfrac,
                    transform=ccrs.PlateCarree(), cmap='RdBu_r', vmin=-0.48, vmax=0.48)
# Hatch where obs-mean trend is non-significant (p > 0.05), land only.
map_signif_c_land = np.where(landmask, map_signif_tempaod_OM, np.nan)
hatch_mask_c = np.ma.masked_invalid(map_signif_c_land)
hatch_mask_c = np.ma.masked_where(hatch_mask_c <= 0.05, hatch_mask_c)
axC.contourf(longitudes, latitudes, hatch_mask_c, levels=[0.05, 1.0],
             hatches=['..'], colors='none', transform=ccrs.PlateCarree())
axC.set_extent([45, 130, -5, 42], crs=ccrs.PlateCarree())
axC.set_title('(c) 2003–2023 temperature trend')
axC.set_aspect('auto')
cbarC = fig.colorbar(pC, ax=axC, orientation='vertical', fraction=0.046, pad=0.04, extend='both')
cbarC.set_label('[°C/dec]')

# ---- Panel D: AOD trend zoom (Asia)
axD = fig.add_subplot(2, 2, 4, projection=ccrs.PlateCarree())
axD.coastlines()
axD.add_feature(cfeature.BORDERS.with_scale('50m'), edgecolor='0.35', linewidth=0.7, zorder=3)
axD.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='white', edgecolor='none', zorder=0)
pD = axD.pcolormesh(longitudes, latitudes, map_trends_tempaod[:, :, 1]*landfrac,
                    transform=ccrs.PlateCarree(), cmap='RdBu_r', vmin=-0.3, vmax=0.3)
# Hatch where AOD trend is non-significant (p > 0.05).
hatch_mask_d = np.ma.masked_invalid(map_signif_aod)
hatch_mask_d = np.ma.masked_where(hatch_mask_d <= 0.05, hatch_mask_d)
axD.contourf(longitudes, latitudes, hatch_mask_d, levels=[0.05, 1.0],
             hatches=['..'], colors='none', transform=ccrs.PlateCarree())
axD.set_extent([45, 130, -5, 42], crs=ccrs.PlateCarree())
axD.set_title('(d) 2003–2023 AOD trend')
axD.set_aspect('auto')
cbarD = fig.colorbar(pD, ax=axD, orientation='vertical', fraction=0.046, pad=0.04, extend='both')
cbarD.set_label('[AOD/dec]')


"""
tempmap_GLB=map_trends_tempaod[:, :, 0]*landfrac
aodmap_GLB=map_trends_tempaod[:, :, 1]*landfrac

# Flatten (mask out NaNs if present)
mask = ~np.isnan(tempmap_GLB) & ~np.isnan(aodmap_GLB)

r_global, p_global = pearsonr(tempmap_GLB[mask], aodmap_GLB[mask])
print("Global correlation:", r_global)
print("Global p-value:", p_global)

#axD.set_extent([55, 120, -10, 40]

lats = np.linspace(-90, 90, 96)
lons = np.linspace(0, 360, 144, endpoint=False)
latmask = (lats >= -10) & (lats <= 40)
lonmask = (lons >= 55) & (lons <= 120)
temp_reg = tempmap_GLB[latmask][:, lonmask]
aod_reg  = aodmap_GLB[latmask][:, lonmask]
mask_reg = ~np.isnan(temp_reg) & ~np.isnan(aod_reg)

r_reg, p_reg = pearsonr(temp_reg[mask_reg], aod_reg[mask_reg])

print("Regional correlation:", r_reg)
print("Regional p-value:", p_reg)
"""

posB = axB.get_position()      # Bbox(x0, y0, width, height)
posC = axC.get_position()      # use the bottom-left map's height as reference
# target height: make axB same height as axC (you can scale factor if you like)
target_height = posC.height
# Keep same x0 and width, place bottom of axB so it vertically centers over original top row
new_y0 = posB.y0 + (posB.height - target_height) / 2.0
# guard: ensure y0 is not negative or overlapping too much
new_y0 = max(0.02, min(new_y0, 0.98 - target_height))
axB.set_position([posB.x0, new_y0, posB.width, target_height])

# --- after creating axB and drawing pB (the pcolormesh) and creating cbarB ---
plt.subplots_adjust(top=0.95, bottom=0.07, left=0.07, right=0.93, hspace=0.3, wspace=0.25)
plt.savefig('FIG1_combined_2x2_fixed.png', dpi=600, bbox_inches='tight')
plt.close(fig)
plt.savefig('FIG1_combined_2x2_fixed.eps', dpi=600, bbox_inches='tight')


stop


# Supplementary: global version of panel C (2003-2023 warming trend)
figS, axS = plt.subplots(figsize=(10, 5.5), subplot_kw={'projection': ccrs.PlateCarree()})
axS.coastlines()
axS.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='white', edgecolor='none', zorder=0)

global_temp_trend = map_trends_tempaod[:, :, 0] * landfrac
global_temp_trend_plot, longitudes_cyclic_s = add_cyclic_point(global_temp_trend, coord=longitudes)
pS = axS.pcolormesh(longitudes_cyclic_s, latitudes, global_temp_trend_plot,
                    transform=ccrs.PlateCarree(), cmap='RdBu_r', vmin=-0.48, vmax=0.48, shading='auto')

# Same hatching logic as panel C: hatch where obs-mean trend is non-significant (p > 0.05), land only.
map_signif_global_land = np.where(landmask, map_signif_tempaod_OM, np.nan)
hatch_mask_global, _ = add_cyclic_point(map_signif_global_land, coord=longitudes)
hatch_mask_global = np.ma.masked_invalid(hatch_mask_global)
hatch_mask_global = np.ma.masked_where(hatch_mask_global <= 0.05, hatch_mask_global)
axS.contourf(longitudes_cyclic_s, latitudes, hatch_mask_global, levels=[0.05, 1.0],
             hatches=['..'], colors='none', transform=ccrs.PlateCarree())

axS.set_extent([-180, 180, -90, 90], crs=ccrs.PlateCarree())
axS.set_title('2003-2023 temperature trend (global)')
cbarS = figS.colorbar(pS, ax=axS, orientation='vertical', fraction=0.046, pad=0.04, extend='both')
cbarS.set_label('[°C/dec]')
plt.savefig('FIGS_warmingTrend_2003-2023_global.png', dpi=600, bbox_inches='tight')
plt.close(figS)











"""
#----------PANEL A
plt.figure(figsize=(12, 6))
regions=['Global land','India']
linethick=[1,2]
for r in range(0,nregions):
    thelabel=f"{regions[r]}, trend: {regions_sst_trends_OM[r]:.2f}°C/dec"
    plt.plot(years,regions_sst_OM[r,:],regcolors[r],linewidth=linethick[r],label=thelabel)
    plt.plot(years,regions_sst_trendlines_OM[r,:],regcolors[r],linestyle='dashed')
plt.title('Mean (of 4 datasets) observed temp. anomaly')
plt.legend()
plt.grid()
#plt.xticks(years)
plt.tight_layout()
plt.savefig('FIG1a_TS_GLBIND.png')


#----------PANEL B
#fig, axs = plt.subplots(figsize=(12, 4), subplot_kw={'projection': ccrs.PlateCarree()})
fig, axs = plt.subplots(figsize=(8, 8), subplot_kw={'projection': ccrs.PlateCarree()})
ax=axs
mainfontsize=12
unit='[°C/dec]'

ax.coastlines()
#c = ax.pcolormesh(longitudes,latitudes,map_perioddiffs, cmap='RdBu_r', vmin=-.75,vmax=.75,transform=ccrs.PlateCarree())
#c = ax.pcolormesh(longitudes,latitudes,map_perioddiffs_OM, cmap='YlOrBr', vmin=0,vmax=1.,transform=ccrs.PlateCarree()) #SHOULD PLOT TRENDS NOT PERIODDIFFS!!!
c = ax.pcolormesh(longitudes,latitudes,map_trends_OM, cmap='RdBu_r', vmin=-0.25,vmax=.25,transform=ccrs.PlateCarree())
#ax.set_extent([45,130,-10,55] ,ccrs.PlateCarree())
ax.set_title('Observed temperature trend, '+str(start_year)+' to '+str(end_year))
ax.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='white', edgecolor='none', zorder=5)
#ax.set_extent([0,359,-15,40] ,ccrs.PlateCarree())
#ax.set_extent([40,110,-20,55] ,ccrs.PlateCarree()) #just the india region
#plt.colorbar(c, ax=ax, orientation='vertical', label='Temperature (°C)')
posplot = ax.get_position() #Get the position of the current panel plot
poscb   = [posplot.x1+0.005, posplot.y0,  posplot.width/20., posplot.height] #Wanted position of colorbar
cb_ax = fig.add_axes(poscb) #Add an extra axes only for the colorbar, to avoid it shrinking only the panels with colorbars
cbar = fig.colorbar(c, cax=cb_ax,orientation="vertical",extend='both')
cbar.ax.tick_params(size=0,labelsize=mainfontsize*0.9) #size=0 to remove the ticks on the righthand side of the colorbar
cbar.set_label(unit, rotation=90,fontsize=mainfontsize*0.8)

plt.savefig('FIG1b_sstOM_trendmap.png')



#----------PANEL C AND D
#fig, axs = plt.subplots(figsize=(12, 4), subplot_kw={'projection': ccrs.PlateCarree()})
fig, axes = plt.subplots(ncols=2,nrows=1,figsize=(12, 8), subplot_kw={'projection': ccrs.PlateCarree()})
ax=axs
mainfontsize=12
unit='[°C/dec]'
themaxes=[.6,.5]
themins=[-.6,-.5]
titles=['2003-2023 temp trend','2003-2023 AOD trend']
for cc in range(0,2):
    ax=axes[cc]
    ax.coastlines()
    c = ax.pcolormesh(longitudes,latitudes,map_trends_tempaod[:,:,cc], cmap='RdBu_r', vmin=themins[cc],vmax=themaxes[cc],transform=ccrs.PlateCarree())
    ax.set_title(titles[cc])
    ax.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='white', edgecolor='none', zorder=5)
    ax.set_extent([55,120,-10,40] ,ccrs.PlateCarree())
    posplot = ax.get_position() #Get the position of the current panel plot
    poscb   = [posplot.x1+0.005, posplot.y0,  posplot.width/20., posplot.height] #Wanted position of colorbar
    cb_ax = fig.add_axes(poscb) #Add an extra axes only for the colorbar, to avoid it shrinking only the panels with colorbars
    cbar = fig.colorbar(c, cax=cb_ax,orientation="vertical",extend='both')
    cbar.ax.tick_params(size=0,labelsize=mainfontsize*0.9) #size=0 to remove the ticks on the righthand side of the colorbar
    cbar.set_label(unit, rotation=90,fontsize=mainfontsize*0.8)

plt.savefig('FIG1cd_tasAOD_trendmap.png')


"""
"""





# Set center at 0, but compress the lower end below -0.25
norm = TwoSlopeNorm(vmin=-1.05, vcenter=0, vmax=1.05)


#a_plotdata=




"""
fig, axs = plt.subplots(figsize=(10, 7), subplot_kw={'projection': ccrs.PlateCarree()})
ax=axs
mainfontsize=12
unit='[°C]'
ax.coastlines()
c = ax.pcolormesh(longitudes, latitudes, map_perioddiffs_OM, cmap='RdBu_r', vmin=-1.05,vmax=1.05,norm=norm, transform=ccrs.PlateCarree())
ax.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='white', edgecolor='none', zorder=5)
#ax.add_feature(cfeature.LAND.with_scale('50m'), facecolor='none', edgecolor='black')
#ax.coastlines(resolution='110m', linewidth=3)
#ax.set_extent([45,110,-10,55] ,ccrs.PlateCarree())
ax.set_extent([0,359,-20,60] ,ccrs.PlateCarree())
#ax.set_title('Temperature change between 1979-1983 and 2019-2023')
ax.set_title('Temperature first and last '+str(nyr)+' years of '+str(start_year)+' to '+str(end_year)+' period')
#plt.colorbar(c, ax=ax, orientation='vertical', label='Temperature (°C)')
posplot = ax.get_position() #Get the position of the current panel plot
poscb   = [posplot.x1+0.005, posplot.y0,  posplot.width/20., posplot.height] #Wanted position of colorbar
cb_ax = fig.add_axes(poscb) #Add an extra axes only for the colorbar, to avoid it shrinking only the panels with colorbars
cbar = fig.colorbar(c, cax=cb_ax,orientation="vertical",extend='both')
cbar.ax.tick_params(size=0,labelsize=mainfontsize*0.9) #size=0 to remove the ticks on the righthand side of the colorbar
cbar.set_label(unit, rotation=90,fontsize=mainfontsize*0.8)

plt.savefig('FIG_sst_OM_perioddiffmap.png')
"""





fig, axs = plt.subplots(figsize=(8, 8), subplot_kw={'projection': ccrs.PlateCarree()})
ax=axs
mainfontsize=12
unit='[°C/dec]'

ax.coastlines()
#c = ax.pcolormesh(longitudes,latitudes,map_perioddiffs, cmap='RdBu_r', vmin=-.75,vmax=.75,transform=ccrs.PlateCarree())
#c = ax.pcolormesh(longitudes,latitudes,map_perioddiffs_OM, cmap='YlOrBr', vmin=0,vmax=1.,transform=ccrs.PlateCarree()) #SHOULD PLOT TRENDS NOT PERIODDIFFS!!!
c = ax.pcolormesh(longitudes,latitudes,map_trends_OM, cmap='YlOrBr', vmin=0,vmax=.25,transform=ccrs.PlateCarree())
#ax.set_extent([45,130,-10,55] ,ccrs.PlateCarree())
ax.set_title('Observed temperature trend, '+str(start_year)+' to '+str(end_year))
ax.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='white', edgecolor='none', zorder=5)
#ax.set_extent([0,359,-15,40] ,ccrs.PlateCarree())
#ax.set_extent([40,110,-20,55] ,ccrs.PlateCarree()) #just the india region
#plt.colorbar(c, ax=ax, orientation='vertical', label='Temperature (°C)')
posplot = ax.get_position() #Get the position of the current panel plot
poscb   = [posplot.x1+0.005, posplot.y0,  posplot.width/20., posplot.height] #Wanted position of colorbar
cb_ax = fig.add_axes(poscb) #Add an extra axes only for the colorbar, to avoid it shrinking only the panels with colorbars
cbar = fig.colorbar(c, cax=cb_ax,orientation="vertical",extend='both')
cbar.ax.tick_params(size=0,labelsize=mainfontsize*0.9) #size=0 to remove the ticks on the righthand side of the colorbar
cbar.set_label(unit, rotation=90,fontsize=mainfontsize*0.8)

plt.savefig('FIG1b_sstOM_trendmap.png')








"""
#----------------
#FIGURE S2
#----------------
noOfCols=1
noOfRows=nfiles
#fig, axes = plt.subplots(nrows=noOfRows,ncols=noOfCols, figsize=(13, 12), subplot_kw={'projection': ccrs.PlateCarree()})
fig, axes = plt.subplots(nrows=noOfRows,ncols=noOfCols, figsize=(13, 20), subplot_kw={'projection': ccrs.PlateCarree()})

mainfontsize=12
unit='[°C/dec]'

for r in range(0,noOfRows):
    ax=axes[r]
    ax.coastlines()
    #c = ax.pcolormesh(longitudes,latitudes,map_perioddiffs, cmap='RdBu_r', vmin=-.75,vmax=.75,transform=ccrs.PlateCarree())
    c = ax.pcolormesh(longitudes,latitudes,map_trends[r,:,:], cmap='YlOrBr', vmin=0,vmax=1.,transform=ccrs.PlateCarree())
    #c = ax.pcolormesh(longitudes,latitudes,map_perioddiffs[r,:,:], cmap='YlOrBr', vmin=0,vmax=1.,transform=ccrs.PlateCarree())
    #ax.set_extent([45,130,-10,55] ,ccrs.PlateCarree())
    ax.set_title(datasets[r]+' observed temperature trend, '+str(start_year)+' to '+str(end_year))
    ax.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='white', edgecolor='none', zorder=5)
    #ax.set_extent([0,359,-15,40] ,ccrs.PlateCarree())
    #plt.colorbar(c, ax=ax, orientation='vertical', label='Temperature (°C)')
    posplot = ax.get_position() #Get the position of the current panel plot
    poscb   = [posplot.x1+0.005, posplot.y0,  posplot.width/20., posplot.height] #Wanted position of colorbar
    cb_ax = fig.add_axes(poscb) #Add an extra axes only for the colorbar, to avoid it shrinking only the panels with colorbars
    cbar = fig.colorbar(c, cax=cb_ax,orientation="vertical",extend='both')
    cbar.ax.tick_params(size=0,labelsize=mainfontsize*0.9) #size=0 to remove the ticks on the righthand side of the colorbar
    cbar.set_label(unit, rotation=90,fontsize=mainfontsize*0.8)

plt.savefig('FIG_sst_allobs_trendmap.png')
"""


stop

"""
#----------------
#FIGURE S1
#----------------
noOfCols=1
noOfRows=nfiles
fig, axes = plt.subplots(nrows=noOfRows,ncols=noOfCols, figsize=(8, 15))

mainfontsize=12
unit='[°C/dec]'
regions=['Global land','India']
linethick=[1,2]
for r in range(0,noOfRows):
    ax=axes[r]

    for rr in range(0,nregions):
        thelabel=f"{regions[rr]}, trend: {regions_sst_trends[rr,r]:.2f}°C/dec"
        ax.plot(years,regions_sst[rr,r,:],regcolors[rr],linewidth=linethick[rr],label=thelabel)
        ax.plot(years,regions_sst_trendlines[rr,r,:],regcolors[rr],linestyle='dashed')
    ax.legend()
    ax.set_title(datasets[r]+' observed temperature trend, '+str(start_year)+' to '+str(end_year))
    ax.set_ylabel('Temperature anomaly [°C]',fontsize=mainfontsize)

plt.subplots_adjust(hspace=0.3, wspace=0.1)  
fig.savefig('FIG_sst_allobs_trendTS.png',bbox_inches='tight', facecolor='white', dpi=100)


"""


"""