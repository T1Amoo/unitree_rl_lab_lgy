"""Standalone target/measured/nominal/fitted plots with a late-window residual view."""
import numpy as np
from protocol import NAMES


def plot_comparison(path,output,joint):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d=np.load(path);t=d['time'];j=NAMES.index(joint)
    fig,axs=plt.subplots(2,2,figsize=(13,7),sharex='col')
    for col,mask in enumerate((np.ones(len(t),bool),t>=max(t[0],t[-1]-10))):
        for name in ('target','real','baseline','fitted'):
            axs[0,col].plot(t[mask],d[name][mask,j],label=name,linewidth=1)
        for name in ('baseline','fitted'):
            axs[1,col].plot(t[mask],(d[name]-d['real'])[mask,j],label=name+' - real')
        axs[0,col].set_title(joint+(' full recording' if col==0 else ' last 10 seconds'))
        axs[0,col].set_ylabel('Position [rad]');axs[1,col].set_ylabel('Residual [rad]')
        axs[1,col].set_xlabel('Time [s]')
        for row in range(2):axs[row,col].grid();axs[row,col].legend()
    fig.tight_layout();fig.savefig(output,dpi=150);plt.close(fig)
