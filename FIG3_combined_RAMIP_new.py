

import glob
import fnmatch
import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
plt.switch_backend('agg')
from matplotlib.cm import get_cmap
import cartopy.feature as cfeature
import cartopy.crs as ccrs
import matplotlib.colors as mcolors    
#import cartopy.crs as ccrs
from func_get_var import func_get_var
#from scipy.stats import ttest_ind
#import scipy.stats as stats
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D


dodiff=0
doanomaly=0

datadir='/div/nac/projects/ramip/processed/series_nc/'
datadir_maps='/div/nac/projects/ramip/processed/epochs_nc/'

chosenvar='tas'
#chosenvar='rsds'
#chosenvar='od550aer'
unit='[°C]'

year_start=2015
year_end=2049
chosenperiod=1 #1=2nd period, which is 2035-2049

regions=['glob','SAS']
regiontypes=[0,1] #0 is box region, 1 is AR6 region
regcolors=['green','black']
nregions=len(regions)

chosenseas=0 #0 is ANN, 2 is JJA
seasons=['Ann', 'MAM', 'JJA', 'SON', 'DJF', 'MJJAS', 'NDJFM']

experiments=['ssp370','ssp370-126aer','ssp370-SAS126aer']
nexp=len(experiments)

lonlatfile=datadir_maps+'tas/epochs_tas_UKESM1-0-LL_r9i1p1f2_ssp370.nc'
lon_values = np.array(func_get_var(lonlatfile,'lon'))
lat_values = np.array(func_get_var(lonlatfile,'lat'))
nlat=len(lat_values)
nlon=len(lon_values)
periods_15yr = np.array(func_get_var(lonlatfile,'periods_15yr'))
seasons = np.array(func_get_var(lonlatfile,'seasons'))



savefig='FIG3_RAMIP.png'

models=['CanESM5-1','CESM2','CNRM-ESM2-1','EC-Earth3-AerChem','SPEAR','GISS-E2-1-G','MIROC6','MRI-ESM2-0','NorESM2-LM','UKESM1-0-LL']
nmodels=len(models)

ensembles=['r1i1p1f1','r2i1p1f1','r3i1p1f1','r4i1p1f1','r5i1p1f1','r6i1p1f1','r7i1p1f1','r8i1p1f1','r9i1p1f1','r10i1p1f1']
nens=len(ensembles)


""" Rectangular boxes - 'box_regions':
'glob' - global mean
'asia' - Asia mean, where Asia is bounded by 67.5 and 145E, 5 and 47.5N 
'europe' - Europe mean, where Europe is bounded by 10W and 40E, 35 and 70N
'natl' - North Atlantic mean, where the North Atlantic is bounded by
         75W and GM, 20 and 60N
'spg' - Subpolar Gyre mean, where the SPG is bounded by 65W and 20W, 55 and 70N
'us' - Contiguous US mean, where the US is bounded by 90 and 75W, 30 and 45N
'nh' - Northern Hemisphere mean
'sh' - Southern Hemisphere mean
'arctic' - Arctic mean, where the Arctic is 60 to 90N
'eas' - The RAMIP East Asia emission region, bounded by 95 and 133E, 20 and 35N
'sas' - The RAMIP South Asia emission region, bounded by 65 and 95E, 5 and 35N
'afr_mde' - The RAMIP North Africa and Middle East region, bounded by 20W and 
            60E, 35S and 35N
'saf' - The RAMIP South Africa region, bounded by 20W and 50E, 35S and 12N 
'nam' - The RAMIP North America region, bounded by 150 and 45W, 25 and 70N
'eur' - The RAMIP Europe region, bounded by 20W and 45E, 35 and 70N
'glob_land' - Global land mean, where 'land' is defined as having at least
              70% of the gridbox covered by land
'nh_land' - Northern Hemisphere land mean
'sh_land' - Southern Hemisphere land mean  """


""" netcdf timeseries_tas_CNRM-ESM2-1_r10i1p1f2_ssp370 {
dimensions:
        years = 86 ;
        lat = 128 ;
        box_regions = 18 ;
        AR6_regions = 18 ;
        seasons = 7 ;
variables:
        float years(years) ;
        float lat(lat) ;
        string box_regions(box_regions) ;
        string AR6_regions(AR6_regions) ;
        string seasons(seasons) ;
        float zonal_means(seasons, years, lat) ;
        float regional_means(seasons, years, box_regions) ;
        float AR6_means(seasons, years, AR6_regions) ;
 """

AR6_regions = ["ARO", "ARP", "CAF", "EAN", "EAS", "EEU", "EPO", "GIC", "MED","NEAF", "NEU", "NPO", "SAH", "SAS", "SEA", "WAF", "WAN", "WCE"]
box_regions = ["glob", "asia", "europe", "natl", "spg", "us", "nh", "sh", "arctic", "eas", "sas", "afr_mde", "saf", "nam", "eur", "glob_land","nh_land", "sh_land", "n_pacific_ocean", "wn_pacific_ocean","en_pacific_ocean"]


lonlatfile=datadir+'tas/timeseries_tas_UKESM1-0-LL_r4i1p1f2_ssp370.nc'
allyears = np.array(func_get_var(lonlatfile,'years'))
# Find the indices of the start and end years
start_index = np.where(allyears == year_start)[0][0]
end_index = (np.where(allyears == year_end)[0][0])+1 #+1 because to include the last year, index must go one step further
nyears=(end_index-start_index)
years=allyears[start_index:end_index]

alldata=np.empty((nregions,nexp,nmodels,nens,nyears))
alldata[:]=np.nan
all_files = glob.glob(os.path.join(datadir+chosenvar, '*')) 
alldata_maps=np.empty((nexp,nmodels,nens,nlat,nlon))
alldata_maps[:]=np.nan
all_files_maps = glob.glob(os.path.join(datadir_maps+chosenvar, '*')) 
for m in range(0,nmodels):
    ensnames=ensembles 
    if models[m]=='MRI-ESM2-0': ensnames=['r101i1p1f1','r102i1p1f1','r103i1p1f1','r104i1p1f1','r105i1p1f1','r106i1p1f1','r107i1p1f1','r108i1p1f1','r109i1p1f1','r110i1p1f1']
    if models[m]=='CNRM-ESM2-1': ensnames=['r1i1p1f2','r2i1p1f2','r3i1p1f2','r4i1p1f2','r5i1p1f2','r6i1p1f2','r7i1p1f2','r8i1p1f2','r9i1p1f2','r10i1p1f2']
    if models[m]=='UKESM1-0-LL': ensnames=['r1i1p1f2','r2i1p1f2','r3i1p1f2','r4i1p1f2','r8i1p1f2','r9i1p1f2','r10i1p1f2','r11i1p1f2','r12i1p1f2','r16i1p1f2'] 
    if models[m]=='GISS-E2-1-G': ensnames=['r1i1p3f1','r2i1p3f1','r3i1p3f1','r4i1p3f1','r5i1p3f1','r6i1p3f1','r7i1p3f1','r8i1p3f1','r9i1p3f1','r10i1p3f1'] 
    if models[m]=='SPEAR': ensnames=['1','2','3','4','5','6','7','8','9','10'] 
    #if models[m]=='MIROC6': ensnames=['01','02','03','04','05','06','07','08','09','10'] 

    for ex in range(0,nexp):
        expname=experiments[ex]
        if models[m]=='CESM2' and expname=='ssp370': expname='ssp370-LE'
        if models[m]=='EC-Earth3-AerChem' and expname=='ssp370': ensnames=['r5i1p1f1','r6i1p1f1','r7i1p1f1','r8i1p1f1','r9i1p1f1','r10i1p1f1','r11i1p1f1','r12i1p1f1','r13i1p1f1','r14i1p1f1'] 
        if models[m]=='EC-Earth3-AerChem' and expname!='ssp370': ensnames=['r1i1p1f1','r2i1p1f1','r3i1p1f1','r4i1p1f1','r5i1p1f1','r6i1p1f1','r7i1p1f1','r8i1p1f1','r9i1p1f1','r10i1p1f1'] 

        for en in range(0,nens):
            filestring='*'+models[m]+'_'+ensnames[en]+'_'+expname+'.nc'

            # Filter files using fnmatch with case insensitivity, as some models have experiment region names in capitol letters
            matches = [file for file in all_files if fnmatch.fnmatchcase(file.lower(), filestring.lower())]
            matches_maps = [file for file in all_files_maps if fnmatch.fnmatchcase(file.lower(), filestring.lower())]

            if len(matches)==1:
                thefile=matches[0]
                for r in range(0,nregions):
                    
                    if regiontypes[r]==0: #box region
                        chosenreg_index = box_regions.index(regions[r])
                        indata = func_get_var(thefile,'regional_means') #regional_means(seasons, years, box_regions)
                    if regiontypes[r]==1: #AR6 region
                        chosenreg_index = AR6_regions.index(regions[r])
                        indata = func_get_var(thefile,'AR6_means') #AR6_means(seasons, years, AR6_regions)
                    thedata = indata[chosenseas,start_index:end_index,chosenreg_index] #0 is ANN season

                    if chosenvar=='tas': thedata=thedata-273.15
                    if chosenvar=='pr': thedata=thedata*86400

                    alldata[r,ex,m,en,:]=thedata
            elif len(matches)==0:
                print('No file found for string '+filestring+', set to NaN...')
                #alldata[r,ex,m,en,:]=np.nan

            if len(matches_maps)==1:
                thefile=matches_maps[0]
                indata = func_get_var(thefile,'means_15yr') #periods_15yr(seasons, periods_15yr, lat,lon)
                thedata = indata[0,chosenperiod,:,:] 
                if chosenvar=='tas': thedata=thedata-273.15
                if chosenvar=='pr': thedata=thedata*86400
                alldata_maps[ex,m,en,:,:]=thedata

            elif len(matches)==0:
                print('No file found for string '+filestring+', set to NaN...')
                #alldata_maps[ex,m,en,:,:]=np.nan

#TEMPORARY FIX OF MISSING CanESM5 STUFF FOR AFR EXPERIMENT!!!
#alldata[:,2,0,:,25]=np.nan#alldata[:,2,0,:,24]

#np.save('AODdata_maps',alldata_maps) #np.empty((nexp,nmodels,nens,nlat,nlon))
#stop

#alldata=np.empty((nregions,nexp,nmodels,nens,nyears))
alldata_EM_MMM=np.nanmean(np.nanmean(alldata,axis=3),axis=2) #alldata_EM_MMM is now size ((nregions,nexp,nyears))


if doanomaly:
    # Calculate the 5-year climatology (mean over the first 5 years)
    clim5 = np.mean(alldata_EM_MMM[..., :5], axis=-1, keepdims=True)

    # Subtract it from the full time series to get anomalies
    anomalies = alldata_EM_MMM - clim5
    alldata_EM_MMM=anomalies



diffexperiments=['ssp370-126aer','ssp370-sas126aer']
ndiffexp=len(diffexperiments)

#alldata=np.empty((nregions,nexp,nmodels,nens,nyears))
alldatadiff=np.empty((nregions,ndiffexp,nmodels,nens,nyears))
#FOR DIFFS I HERE DO E.G. ssp370-126aer minus ssp370.
#THIS GIVES TEMPERAURE IMPACTS OF AEROSOL MITIGATION
alldatadiff[:,0,:,:,:]=alldata[:,1,:,:,:]-alldata[:,0,:,:,:] 
alldatadiff[:,1,:,:,:]=alldata[:,2,:,:,:]-alldata[:,0,:,:,:] 
alldatadiff_EM_MMM=np.nanmean(np.nanmean(alldatadiff,axis=3),axis=2) #(nregions,ndiffexp,nyears))


#stop

alldatadiff_maps=np.empty((ndiffexp,nmodels,nens,nlat,nlon)) #((nexp,nmodels,nens,nlat,nlon))
alldatadiff_maps[0,:,:,:,:]=alldata_maps[1,:,:,:,:]-alldata_maps[0,:,:,:,:] 
alldatadiff_maps[1,:,:,:,:]=alldata_maps[2,:,:,:,:]-alldata_maps[0,:,:,:,:] 
alldatadiff_maps_EM_MMM=np.nanmean(np.nanmean(alldatadiff_maps,axis=1),axis=1) #(ndiffexp,nlat,nlon))
alldatadiff_maps_EM=np.nanmean(alldatadiff_maps,axis=2) #(ndiffexp,nmodels,nlat,nlon))


if dodiff:
    #years[10]=2025
    #years[34]=2049
    sy=10
    ey=35
    dt_ind=alldatadiff_EM_MMM[1,:]
    dt_ind_meandiff=np.nanmean(dt_ind[sy:ey])
    print('Mean temp change for India for 2025-2049 is '+str(dt_ind_meandiff))
    dt_glb=alldatadiff_EM_MMM[0,:]
    dt_glb_meandiff=np.nanmean(dt_glb[sy:ey])
    print('Mean temp change for Global for 2025-2049 is '+str(dt_glb_meandiff))



plotvar_abs=alldata_EM_MMM #((nregions,nexp,nyears))
plotvar_diff=alldatadiff_EM_MMM #(nregions,ndiffexp,nyears))
trends=np.empty((nregions,nexp)) #trends in C/decade for all three experiments
trends_allmodels=np.full((nregions,nexp,nmodels),np.nan) #trends in C/decade for all three experiments
difftrends=np.empty((nregions,ndiffexp)) #trends for the difference between the two last and the first experiment
for r in range(0,nregions):
    for e in range(0,nexp):
        data=plotvar_abs[r,e,:] #just MMM
        indices = ~np.isnan(data)
        trend=np.polyfit(years[indices],data[indices],1)
        trends[r,e] = trend[0] * 10 #Calculate trend per decade (slope * 10)
        for m in range(0,nmodels):
            #alldata=np.empty((nregions,nexp,nmodels,nens,nyears))
            data=np.nanmean(alldata[r,e,m,:,:],axis=0) #nyears long vector
            indices = ~np.isnan(data)
            if np.sum(indices)>5:
                trend=np.polyfit(years[indices],data[indices],1)
            trends_allmodels[r,e,m] = trend[0] * 10 
        if e<(nexp-1):
            data=plotvar_diff[r,e,:] #model no. nmodels is MMM
            indices = ~np.isnan(data)
            trend=np.polyfit(years[indices],data[indices],1)
            difftrends[r,e] = trend[0] * 10 #Calculate trend per decade (slope * 10)

difftrends_allmodels=np.full((nregions,ndiffexp,nmodels),np.nan) #trends for the difference between the two last and the first experiment
#size is ((nregions,ndiffexp,nmodels))
for r in range(0,nregions):
    for e in range(0,nexp-1):
        for m in range(0,nmodels):
            data=np.nanmean(alldatadiff[r,e,m,:,:],axis=0)
            indices = ~np.isnan(data)
            if np.sum(indices)>0:
                trend=np.polyfit(years[indices],data[indices],1)
                difftrends_allmodels[r,e,m] = trend[0] * 10 #Calculate trend per decade (slope * 10)


#--------------Read emission data for so2 panel------
#NOTE: these emissions are averaged over the region reglim=[65,95,5,35] 
emiso2_hist=np.load('emiso2_historical_IND.npy')
emiso2=np.load('emiso2_future_IND.npy')
#Set time period that I want to plot
start_year=2015
end_year=2100
years_fut_so2 = np.arange(start_year, end_year+1)
start_yearH=1850
end_yearH=2014
years_hist_so2 = np.arange(start_yearH, end_yearH+1)






hatchlim=0.7





#VARIABLES TO USE FOR PLOTTING MULTI-PANEL PLOT
#
#------Panel a, SO2 emissions:
# 1) plot (years_hist_so2,emiso2_hist) as solid black line
# 2) plot(years_fut_so2, emiso2[0,:]) as dashed dark grey line
# 3) plot(years_fut_so2, emiso2[1,:]) as dotted light grey line
# Need to label the two latter lines by experiment:
# experiments=['ssp370','ssp126'], nexp=len(experiments)
#
#------Panel b, barplot of dT globally and over India
# Variables to plot are trends and difftrends:
# trends, size ((nregions,nexp)) #trends in C/decade for all three experiments
# difftrends=np.empty((nregions,ndiffexp)) #trends for the difference between the two last and the first experiment
# Here nregions=len(regions), where regions=['Global','India']
# plotexperiments=['ssp370','ssp126','ssp370-126aer','ssp370-SAS126aer']
# This panel shall be a barplot. I want two groups of bars, one for global and one for India.
# In each group of bars I want the following individual bars:
# - one bar of the given region i's trend for ssp370, so trends[i,0], dark grey color
# - one bar of the given region i's trend for ssp126, so trends[i,1], light grey color
# - one bar for the trend difference, so difftrends[i,0], 'steelblue' color
#
#------Panel c, map plot over Asia, of near-term dT for the global experiment diff: ssp370-126aer minus ssp370
# Map based on array alldatadiff_maps_EM_MMM, size ((ndiffexp,nlat,nlon))
# map extent [55, 120, -10, 40]
# nlat=len(lat_values)
# nlon=len(lon_values)
# Here I want to plot alldatadiff_maps_EM_MMM[0,:,:] (ssp370-126aer)
#
#------Panel d, map plot over Asia, of near-term dT for the SAS experiment diff: ssp370-SAS126aer minus ssp370
# Like panel c, but here I want to plot alldatadiff_maps_EM_MMM[1,:,:] (ssp370-SAS126aer)
#


fig = plt.figure(figsize=(14, 10))

# --- Colors for experiments ---
color_370 = 'dimgray'
color_126 = "#978F8F"
color_emdiff = '#B7410E'  # rust red

# ---- Panel A: time series of SO2 over India (top-left)
axA = fig.add_subplot(2, 2, 1)

# Add a soft gradient/fade-like shading for 2035–2050
#axA.axvspan(2035, 2050, color='lightgrey', alpha=0.25, zorder=0)
axA.axvspan(2035, 2050, color=color_emdiff, alpha=0.075, zorder=0)


# Plot lines
axA.plot(years_hist_so2, emiso2_hist, 'black', linewidth=2)
axA.plot(years_fut_so2, emiso2[0, :], color=color_370, linewidth=2, linestyle='dashed', label='ssp370')
axA.plot(years_fut_so2, emiso2[1, :], color=color_126, linewidth=2, linestyle='dotted', label='ssp126')

## Add difference line (SSP370 − SSP126)
#axA.plot(years_fut_so2, emiso2[1, :] - emiso2[0, :],
#         color=color_emdiff, linewidth=1.8, linestyle='solid', label='Mitigated aerosol emissions\nif following SSP126 instead of SSP370')#, label='Difference (SSP370 − SSP126)')
axA2 = axA.twinx()

line_diff, = axA2.plot(years_fut_so2,emiso2[1, :] - emiso2[0, :],color=color_emdiff,linewidth=1.8,linestyle='solid',label='Mitigated aerosol if\nfollowing ssp126\n instead of ssp370')

# Color the right axis to match the difference line
axA2.spines['right'].set_color(color_emdiff)
axA2.tick_params(axis='y', colors=color_emdiff)
axA2.set_ylabel('Difference (kg/m²/s)', color=color_emdiff, fontsize=12)
axA2.set_ylim([-5.5e-11, 3e-11])

# Formatting
axA.set_title('(a) South Asian SO₂ emissions', fontsize=14)
axA.set_xlim([1975, 2050])
#axA.legend(fontsize=11)
# Combine legends from both axes
lines_main, labels_main = axA.get_legend_handles_labels()
lines_diff, labels_diff = axA2.get_legend_handles_labels()
#axA.legend(lines_main + lines_diff, labels_main + labels_diff, fontsize=11)
axA.legend(lines_main + lines_diff,labels_main + labels_diff,fontsize=11,loc='upper left',bbox_to_anchor=(0.02, 0.98),frameon=True)
axA.grid(True, alpha=0.3)
axA.set_xlabel('Year', fontsize=12)
axA.set_ylabel('(kg/m²/s)', fontsize=12)
axA.text(
    0.99, 0.005, '2035-2049',
    transform=axA.transAxes,
    ha='right', va='bottom',
    color=axA2.yaxis.label.get_color(),
    fontsize=11
)


# ---- Panel B: barplot of dT globally and over India, for different experiments, hist + future
axB = fig.add_subplot(2, 2, 2)

#These are calculated in FIG1_obstemp_comp.py
#regions_sst_trends=[[0.26240092, 0.27428122, 0.25614925, 0.26487574], #GLB
#       [0.2117145 , 0.22370795, 0.18931121, 0.21270204]] #IND
regions_sst_trends=[[0.26398796, 0.24487964, 0.23702228, 0.23665176],
       [0.22132531, 0.22524707, 0.18169027, 0.20497543]]
means_histobs=np.nanmean(regions_sst_trends,axis=1) #((nregions)) sized array
stds_histobs=np.nanstd(regions_sst_trends,axis=1)

means_hist=np.load('histwarming_1975-2014_DAMIP_mean.npy') #((2)) GLB, IND-LND - first 0 is historical, second 0 is slope
stds_hist=np.load('histwarming_1975-2014_DAMIP_std.npy')


# --- Colors ---
hatch_color = '#f5f5f5'
error_color = 'k'
regions=['Global','South Asia']

## --- Compute means and stds safely (replace NaN with 0) ---
#means = np.where(np.isfinite(difftrends), difftrends, 0) #difftrends=np.empty((nregions,ndiffexp)) 
#stds = np.nanstd(difftrends_allmodels, axis=2)
#stds = np.where(np.isfinite(stds), stds, 0)


#trends=np.empty((nregions,nexp)) #trends in C/decade for all three experiments
#trends_allmodels=np.empty((nregions,nexp,nmodels)) #trends in C/decade for all three experiments
means=trends
stds=np.nanstd(trends_allmodels,axis=2) #gives me an ((nregions,nexp)) array


barwidth = 0.85
gap = 0.6

# --- X positions ---
#x_obs = np.array([0, 1])  # Global, India (observed)
x_obs = np.array([-0.5, 1])  # Global, India (observed)

x_mod_glb = np.arange(3) + x_obs[-1] + gap + 1
x_mod_ind = x_mod_glb + 3 + gap

# --- Colors & hatching ---
region_colors = ["black", "olive"]
#hatches = [None, "//", "xx"]
hatches = [None, None, "//"]
frame_width = barwidth * 1.1 

# =========================
# Group 1: OBSERVED
# =========================
axB.axvspan(-1.5, 1.75, color="lightgrey", alpha=0.3, zorder=0)

for r in range(2):
    axB.bar(
        x_obs[r],
        means_hist[r],
        yerr=stds_hist[r],
        width=barwidth*0.7,
        color=region_colors[r],
        edgecolor="black",
        error_kw=dict(ecolor="0.4", lw=1.5),  # ← grey whiskers
        capsize=5,
        zorder=3
    )
    axB.plot(
    x_obs[r] + barwidth/2+0.1,#x_obs[r],
    means_histobs[r],
    marker='D',
    markersize=4,          # twice the previous size
    markerfacecolor=region_colors[r], # no filling
    markeredgecolor='black',
    alpha=0.8,
    markeredgewidth=1,    # thick edge
    zorder=6
    )
    axB.errorbar(
        x_obs[r] + barwidth/2+0.1,
        means_histobs[r],
        yerr=stds_histobs[r],
        fmt='none',
        ecolor='0.4',
        elinewidth=1.5,
        capsize=4,
        zorder=5
    )
    """
    axB.hlines(
        y=means_histobs[r],
        xmin=x_obs[r] - barwidth/2,
        #xmax=x_obs[r] + barwidth/2,
        xmax=x_obs[r] + barwidth/2-0.1,
        colors=region_colors[r],
        linewidth=2,
        linestyle='solid',
        zorder=6
    )
    for o in range(0,4):
        axB.plot(
        x_obs[r] + barwidth/2,
        regions_sst_trends[r][o],
        marker='o',
        markersize=3,          # twice the previous size
        markerfacecolor=region_colors[r], # no filling
        markeredgecolor='black',
        markeredgewidth=0.5,    # thick edge
        zorder=6
    )
    """
# Text label above observed group
axB.text(
    0, 0.87,
    "1975–2014\n warming rate",
    transform=axB.get_xaxis_transform(),
    ha="center",
    fontsize=12,
    fontweight="bold"
)

# --- Proxy artists ---
bar_proxy = Rectangle(
    (0, 0), 1, 1,
    facecolor=region_colors[0],
    edgecolor="black"
)

diamond_proxy = Line2D(
    [0], [0],
    marker='D',
    markersize=6,
    markerfacecolor=region_colors[0],
    markeredgecolor='black',
    linestyle='None'
)

# --- Small observation legend (top-left) ---
leg_obs = axB.legend(
    [bar_proxy, diamond_proxy],
    ["DAMIP", "Observed"],
    loc="upper left",
    bbox_to_anchor=(0.02, 0.84),  # ↓ move down (1.0 is top)
    fontsize=11,
    frameon=True
)

# IMPORTANT: keep this legend when adding others later
axB.add_artist(leg_obs)


# =========================
# Group 2: MODELS – GLOBAL
# =========================
for e in range(3):
    axB.bar(
        x_mod_glb[e]-1+1.5 if e ==0 else x_mod_glb[e]-1,
        means[0, e],
        yerr=stds[0, e],
        width=barwidth if e ==0 else barwidth*0.7,
        color="black",
        alpha=0.5 if e > 0 else None,
        hatch=hatches[e],
        edgecolor="black",
        capsize=5,
        error_kw=dict(ecolor="0.4", lw=1.5),  # ← grey whiskers
        zorder=5 if e==0 else 3,  
        label='RAMIP, '+experiments[e]# if e == 0 else None
    )

# =========================
# Group 3: MODELS – INDIA
# =========================
for e in range(3):
    axB.bar(
        x_mod_ind[e]-2+1.5 if e ==0 else x_mod_ind[e]-2,
        means[1, e],
        yerr=stds[1, e],
        width=barwidth if e ==0 else barwidth*0.7,
        color="olive",
        alpha=0.5 if e > 0 else None,  
        zorder=5 if e==0 else 3,      
        hatch=hatches[e],
        edgecolor="black",
        error_kw=dict(ecolor="0.3", lw=1.5),  # ← grey whiskers
        capsize=5
    )


# =========================
# X-axis labels
# =========================
xticks = list(x_obs) + [np.mean(x_mod_glb), np.mean(x_mod_ind)]
xticks[2]=xticks[2]-0.5
xticks[3]=xticks[3]-1.5
xticklabels = [
    regions[0],
    regions[1],
    regions[0],
    regions[1]
]

axB.set_xticks(xticks)
axB.set_xticklabels(xticklabels, fontsize=11)
axB.set_xlim([-1.5,7])
axB.set_ylim([0.,1]) #0.92
axB.axvline(x=0.3, color='grey', linewidth=0.6, alpha=0.6, zorder=0)
axB.axvline(x=4.35, color='grey', linewidth=0.6, alpha=0.6, zorder=0)

# =========================
# Group title for modeled part
# =========================
axB.text(
    4.5,#x_mod_glb[0] + x_mod_ind[-1]) / 2,
    0.92,#1.05,
    "2015–2049 warming rate",
    transform=axB.get_xaxis_transform(),
    ha="center",
    fontsize=12,
    fontweight="bold"
)

# =========================
# Formatting
# =========================
axB.set_ylabel("Warming rate (°C / decade)", fontsize=12)
axB.set_title("(b) Global and South Asian warming rates", fontsize=14)
axB.grid(axis="y", alpha=0.3)

# Legend (experiments only)
#axB.legend(fontsize=10, title_fontsize=14,loc="upper right")
axB.legend(loc="upper right",
    bbox_to_anchor=(0.98, 0.92),  # larger x moves the experiments legend right
    fontsize=11)


# ---- Panel C: temp trend zoom (Asia)
axC = fig.add_subplot(2, 2, 3, projection=ccrs.PlateCarree())
axC.coastlines()
axC.add_feature(cfeature.BORDERS.with_scale('50m'), edgecolor='0.35', linewidth=0.7, zorder=3)
axC.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='white', edgecolor='none', zorder=0)



latlonfile = '/div/qbo/users/bjornhs/AnthroTemp/2023/landfrac_GFgrid.nc'
ds = xr.open_dataset(latlonfile)
target_lats=np.array(func_get_var(latlonfile,'lat'))
target_lons=np.array(func_get_var(latlonfile,'lon'))
# Create the target meshgrid for lat/lon (needed for interpolation points)
target_lon_grid, target_lat_grid = np.meshgrid(target_lons, target_lats)
IGPmask=np.load('IGPmask.npy')


# --- Compute 70% sign agreement mask ---
#alldatadiff_maps_EM=np.nanmean(alldatadiff_maps,axis=2) #(ndiffexp,nmodels,nlat,nlon))
chosenexp=0 #ssp370-126aer

#difftrends_allmodels: ((nregions,ndiffexp,nmodels))
#Contribution of chosenexp to difftrends_allmodels in SAS is difftrends_allmodels[1,chosenexp,:], size ((nmodels))
#meancontribution=np.nanmean(difftrends_allmodels[1,chosenexp,:]) #mean contribution of chosenexp to the warming rate difference in SAS across models
#stdcontribution=np.nanstd(difftrends_allmodels[1,chosenexp,:]) #std of contribution of chosenexp to the warming rate difference in SAS across models
period = (years >= 2035) & (years <= 2049)
meancontribution = np.nanmean(alldatadiff[1, chosenexp, :, :, period]) #alldatadiff=np.empty((nregions,ndiffexp,nmodels,nens,nyears))
stdcontribution = np.nanstd(alldatadiff[1, chosenexp, :, :, period])
print('Mean contribution of '+diffexperiments[chosenexp]+' to the warming rate in SAS across models is '+str(meancontribution)+' ± '+str(stdcontribution)+' °C/decade')
contribution_text = (
    'Global aerosol mitigation\ninduces South Asian warming of\n'
    + f'{meancontribution:.2f} ± {stdcontribution:.2f} °C\n'
)


data = alldatadiff_maps_EM[chosenexp, :, :, :]   # (models, lat, lon)
pos_count = np.sum(data > 0, axis=0) # Count positive and negative across models (ignoring NaNs)
neg_count = np.sum(data < 0, axis=0)
valid_count = np.sum(~np.isnan(data), axis=0) # Count number of models with valid data
frac_agree = np.maximum(pos_count, neg_count) / valid_count # Fraction of models agreeing on the sign
sign_agreement_mask = (frac_agree >= hatchlim) & (valid_count > 5) # Mask: True where >=70% of models agree in sign AND at least 5 models has data
#hatch_arr = np.where(sign_agreement_mask, 1.0, np.nan)# --- Make a numeric array with 1 where hatch needed, NaN otherwise ---
hatch_arr = np.where(sign_agreement_mask,np.nan,1.0)# --- Make a numeric array with 1 where hatch needed, NaN otherwise ---

pC = axC.pcolormesh(lon_values, lat_values, alldatadiff_maps_EM_MMM[0,:,:],#*landfrac,
                    transform=ccrs.PlateCarree(), cmap='RdBu_r', vmin=-1, vmax=1)

cs = axC.contourf(lon_values, lat_values, hatch_arr,
    levels=[0.5, 1.5],          # draws a filled region only where hatch_arr==1
    hatches=['..'],           # the hatch pattern
    colors='none',              # no fill color (so underlying pcolormesh shows)
    transform=ccrs.PlateCarree()
)
#igp_mask = np.load('IGPmask_72x144.npy')
#igp_contourC = axC.contourf(lon_values, lat_values, igp_mask, levels=[0.5, 1.5], colors='none', hatches=['..'], transform=ccrs.PlateCarree(), zorder=10)
igp_mask = IGPmask
igp_contourC = axC.contourf(target_lons, target_lats, igp_mask, levels=[0.5, 1.5], colors='none', hatches=['..'], transform=ccrs.PlateCarree(), zorder=10)
for collection in getattr(igp_contourC, 'collections', [igp_contourC]):
    collection.set_edgecolor('white')
    collection.set_linewidth(0)
#test=np.squeeze(np.nanmean(np.nanmean(alldata_maps[0,:,:,:,:],axis=0),axis=0)) #np.empty((nexp,nmodels,nens,nlat,nlon))
#pC = axC.pcolormesh(lon_values, lat_values, test,#*landfrac,
#                    transform=ccrs.PlateCarree(), cmap='RdBu_r', vmin=0, vmax=1)
axC.set_extent([55, 120, -10, 40], crs=ccrs.PlateCarree())
axC.set_title('(c) 2035-2049 mean temperature change\ndue to global aerosol mitigations',fontsize=14)
axC.text(
    0.03,
    0.03,
    contribution_text,
    transform=axC.transAxes,
    ha='left',
    va='bottom',
    fontsize=11,
    zorder=10,
    bbox=dict(facecolor='white', alpha=0.9, edgecolor='none', boxstyle='round,pad=0.25')
)
cbarC = fig.colorbar(pC, ax=axC, orientation='vertical', fraction=0.046, pad=0.04, extend='both')
cbarC.set_label('[°C]')

#axC.set_title("") # Remove default title
#axC.text(0.5, 1.08,"(c) 2035-2049 temperature change",transform=axC.transAxes,ha="center", va="bottom",fontsize=14)
#axC.text(0.47, 1.02,"due to global ",transform=axC.transAxes,ha="right", va="bottom",fontsize=14,color="black")
#axC.text(0.47, 1.02,"aerosol mitigations",transform=axC.transAxes,ha="left", va="bottom",fontsize=14,color=color_emdiff)


# ---- Panel D: AOD trend zoom (Asia)
axD = fig.add_subplot(2, 2, 4, projection=ccrs.PlateCarree())
axD.coastlines()
axD.add_feature(cfeature.BORDERS.with_scale('50m'), edgecolor='0.35', linewidth=0.7, zorder=3)
axD.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='white', edgecolor='none', zorder=0)

# --- Compute 70% sign agreement mask ---
#alldatadiff_maps_EM=np.nanmean(alldatadiff_maps,axis=2) #(ndiffexp,nmodels,nlat,nlon))
chosenexp=1 #ssp370-SAS126aer

#difftrends_allmodels: ((nregions,ndiffexp,nmodels))
#Contribution of chosenexp to difftrends_allmodels in SAS is difftrends_allmodels[1,chosenexp,:], size ((nmodels))
#meancontribution=np.nanmean(difftrends_allmodels[1,chosenexp,:]) #mean contribution of chosenexp to the warming rate difference in SAS across models
#stdcontribution=np.nanstd(difftrends_allmodels[1,chosenexp,:]) #std of contribution of chosenexp to the warming rate difference in SAS across models
period = (years >= 2035) & (years <= 2049)
glbcontribution = meancontribution
meancontribution = np.nanmean(alldatadiff[1, chosenexp, :, :, period])
stdcontribution = np.nanstd(alldatadiff[1, chosenexp, :, :, period])
print('Mean contribution of '+diffexperiments[chosenexp]+' to the warming rate in SAS across models is '+str(meancontribution)+' ± '+str(stdcontribution)+' °C/decade')
percentage_contribution = (meancontribution / glbcontribution * 100)  # Example value for the percentage of global contribution
contribution_text = (
    'South Asian aerosol mitigation\ninduces South Asian warming of\n'
    + f'{meancontribution:.2f} ± {stdcontribution:.2f} °C\n({percentage_contribution:.0f} % of warming from global aerosol mitigation)'
)

data = alldatadiff_maps_EM[chosenexp, :, :, :]   # (models, lat, lon)
pos_count = np.sum(data > 0, axis=0) # Count positive and negative across models (ignoring NaNs)
neg_count = np.sum(data < 0, axis=0)
valid_count = np.sum(~np.isnan(data), axis=0) # Count number of models with valid data
frac_agree = np.maximum(pos_count, neg_count) / valid_count # Fraction of models agreeing on the sign
sign_agreement_mask = (frac_agree >= hatchlim) & (valid_count > 5) # Mask: True where >=70% of models agree in sign AND at least 5 models has data
#hatch_arr = np.where(sign_agreement_mask, 1.0, np.nan)# --- Make a numeric array with 1 where hatch needed, NaN otherwise ---
hatch_arr = np.where(sign_agreement_mask,np.nan,1.0)# --- Make a numeric array with 1 where hatch needed, NaN otherwise ---


pD = axD.pcolormesh(lon_values, lat_values, alldatadiff_maps_EM_MMM[1,:,:],#*landfrac,
                    transform=ccrs.PlateCarree(), cmap='RdBu_r', vmin=-1, vmax=1)
cs = axD.contourf(lon_values, lat_values, hatch_arr,
    levels=[0.5, 1.5],          # draws a filled region only where hatch_arr==1
    hatches=['..'],           # the hatch pattern
    colors='none',              # no fill color (so underlying pcolormesh shows)
    transform=ccrs.PlateCarree()
)
#plot IGP mask on top of the pcolormesh as WHITE dots
igp_contourD = axD.contourf(target_lons, target_lats, igp_mask, levels=[0.5, 1.5], colors='none', hatches=['..'], transform=ccrs.PlateCarree(), zorder=10)
for collection in getattr(igp_contourD, 'collections', [igp_contourD]):
    collection.set_edgecolor('white')
    collection.set_linewidth(0)
#igp = axD.contourf(lon_values, lat_values, igp_mask,
#    levels=[0.5, 1.5],          # draws a filled region only where hatch_arr==1
#    hatches=['..'],           # the hatch pattern
#    colors='none',              # no fill color (so underlying pcolormesh shows)
#    transform=ccrs.PlateCarree()
#)
axD.set_extent([55, 120, -10, 40], crs=ccrs.PlateCarree())
axD.set_title('(d) 2035-2049 temperature change\ndue to South Asian aerosol mitigations',fontsize=14)
axD.text(
    0.03,
    0.03,
    contribution_text,
    transform=axD.transAxes,
    ha='left',
    va='bottom',
    fontsize=11,
    zorder=10,
    bbox=dict(facecolor='white', alpha=0.9, edgecolor='none', boxstyle='round,pad=0.25')
)
cbarD = fig.colorbar(pD, ax=axD, orientation='vertical', fraction=0.046, pad=0.04, extend='both')
cbarD.set_label('[°C]')
#axD.set_title("")
#axD.text(0.5, 1.08, "(d) Near-term temperature change", transform=axD.transAxes,
#         ha="center", va="bottom", fontsize=14)
#axD.text(0.47, 1.02, "due to Indian ", transform=axD.transAxes,
#         ha="right", va="bottom", fontsize=14)
#axD.text(0.47, 1.02, "aerosol mitigations", transform=axD.transAxes,
#         ha="left", va="bottom", fontsize=14, color=color_emdiff)


plt.subplots_adjust(hspace=0.35,wspace=0.35)  
with plt.rc_context({'hatch.linewidth': 1.5}):
    plt.savefig('FIGS3_RAMIP_compfig.png')



sas_glb=alldatadiff_maps_EM_MMM[0,:,:] #sas response to global mitigation
sas_sas=alldatadiff_maps_EM_MMM[1,:,:] #sas response to south asian mitigation

# Regional average over South Asia: 65-95E, 5-35N
region_mask = (
    (lon_values >= 65) & (lon_values <= 95)
)[None, :] & (
    (lat_values >= 5) & (lat_values <= 35)
)[:, None]

sas_glb_regmean = np.nanmean(sas_glb[region_mask])
sas_sas_regmean = np.nanmean(sas_sas[region_mask])

if np.isfinite(sas_glb_regmean) and sas_glb_regmean != 0:
    sas_sas_pct_of_total = 100.0 * sas_sas_regmean / sas_glb_regmean
else:
    sas_sas_pct_of_total = np.nan

print('Regional mean sas_glb (65-95E, 5-35N):', sas_glb_regmean)
print('Regional mean sas_sas (65-95E, 5-35N):', sas_sas_regmean)
print('sas_sas as % of sas_glb:', sas_sas_pct_of_total)


