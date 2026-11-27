"""Plotting helpers (polar-stereographic overview of a model state)."""
import numpy as np
import xarray as xr
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import matplotlib.path as mpath
import matplotlib.ticker as mticker
from matplotlib.colors import BoundaryNorm

s2d = 1/86400.

def add_cyc_point(ds):
    """
    Add cyclic point to xarray object with coordinate x
    """
    ds=xr.concat([ds, ds.isel(x=slice(0,1)).assign_coords(x=[180])], dim='x')
    ds=xr.concat([ds.isel(x=slice(0,1)).assign_coords(x=[-180]), ds], dim='x')
    return ds

def make_ax_circular(ax):
    """
    Make an axes circular, useful for polar stereographic projections
    """
    theta = np.linspace(0, 2*np.pi, 100)
    center, radius = [0.5, 0.5], 0.5
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    circle = mpath.Path(verts * radius + center) 
    ax.set_boundary(circle, transform=ax.transAxes)
    return ax

def add_gridlines(ax):
    """
    Add gridlines to plot
    """
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, 
                  linewidth=2, color='gray', alpha=0.5, linestyle='--')
    gl.bottom_labels = False
    #gl.xlabel_bottom = False
    gl.xlines = False
    gl.ylocator = mticker.FixedLocator([45,60,75])
    gl.xlocator = mticker.FixedLocator([])
    #gl.xlocator = mticker.FixedLocator([-180, -45, 0, 45, 180])
    return ax


def plot_overview(sln, levels=[None,None], var=['vortp','theta'], proj=ccrs.NorthPolarStereo()):
    
    """
    Plot vorticity and theta (or any two variables of interest) on 2 panel plot
    """
    label_dict = {'vort': r"$\zeta$", 'vortp': r"$\zeta'$", 'theta':r"$\theta$", 'thetap':r"$\theta'$"}
    unit_dict = {'vort': r'(x$10^5$ s$^{-1}$)', 'vortp': r'(x$10^5$ s$^{-1}$)', 'theta': r"(K)", 'thetap': r"(K)"}
                  
    assert set(var).issubset(label_dict.keys()),  "please choose two from the following: " +str(list(label_dict.keys()))
    #plt.ioff()
    fig, axs = plt.subplots(1,2, subplot_kw={'projection': proj}, figsize=(7,5), sharex=True, sharey=True)
    #sln = xr.concat([sln, sln.isel(x=slice(0,1)).assign_coords(x=[180])], dim='x')
    sln = add_cyc_point(sln)
    
    axs[0].set_extent([-179.9, 179.9, 30, 90], crs=ccrs.PlateCarree())
        
    #temporary addition due to cartopy's bug with certain contourf levels not showing
    cmap = plt.colormaps['bwr']
    norm = BoundaryNorm(levels[0], ncolors=cmap.N, clip=True)
           
    cf=axs[0].pcolormesh(sln.x,sln.y,sln[var[0]]*1e5, transform=ccrs.PlateCarree(), cmap = cmap, norm=norm)
    axs[0].set_title(label_dict[var[0]])
    plt.colorbar(cf,ax=axs[0],orientation='horizontal', label = unit_dict[var[0]])
    
    
    axs[1].set_title(label_dict[var[1]])
    cf= axs[1].contourf(sln.x,sln.y,sln[var[1]], levels=levels[1], extend='both',cmap = 'RdBu_r',
                        transform=ccrs.PlateCarree())
    cbar=plt.colorbar(cf,ax=axs[1],orientation='horizontal', label = unit_dict[var[1]])
    plt.setp(cbar.ax.get_xticklabels()[::2], visible=False)

    
    for ax in axs:
        #make axes circular, add gridlines, wind vectors and title
        thin=4
        if proj==ccrs.NorthPolarStereo():
            make_ax_circular(ax)
        add_gridlines(ax)
        ax.text(0.5, -0.1, 't = {:.0f} days'.format(sln.time.data*s2d), horizontalalignment='center',
             verticalalignment='top', transform=ax.transAxes)
        q=ax.quiver(sln.x.data[::thin],sln.y.data[::thin], sln.u.data[::thin,::thin], sln.v.data[::thin,::thin],
                    width=0.01, transform=ccrs.PlateCarree(), scale=60, scale_units='inches')
        ax.quiverkey(q, X=0.9, Y=1.0, U=10,label='10 m/s', labelpos='N')
    #plt.ion()
    return fig,axs

