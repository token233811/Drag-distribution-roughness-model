import json
import math
from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy import fft


def correlation_length(field, axis, spacing):
    """First periodic height-ACF 1/e crossing; no integral fallback."""
    c = axial_correlation(field, axis)
    c = c / c[0]
    hits = np.flatnonzero(c[1:] <= 1 / np.e) + 1
    if not len(hits):
        raise ValueError(f"The height ACF on axis {axis} has no 1/e crossing; the current DRM correlation length is undefined.")
    j = int(hits[0])
    return float(spacing * (j - 1 + (c[j-1] - 1/np.e) / (c[j-1] - c[j])))


def calculate_ks(height, dx, dy, flow="+x"):
    """Return dimensional ks and intermediate quantities.
    """
    raw = np.asarray(height, dtype=float)
    if raw.ndim != 2 or min(raw.shape) < 3 or not np.isfinite(raw).all():
        raise ValueError("Height must be a finite 2-D array with at least 3 cells per axis and no NaN/Inf values.")
    if not np.isfinite([dx, dy]).all() or min(dx, dy) <= 0:
        raise ValueError("dx and dy must be finite positive values in the same length unit as height.")
    if flow == "-x":
        raw = raw[:, ::-1]
    elif flow in ("+y", "-y"):
        raw = raw.T if flow == "+y" else raw.T[:, ::-1]
        dx, dy = dy, dx
    elif flow != "+x":
        raise ValueError("flow must be +x, -x, +y, or -y.")
    h = np.asarray(raw, dtype=np.float32)
    h = np.ascontiguousarray(h - np.float32(h.mean(dtype=float)))
    if not np.isfinite(h).all() or np.ptp(h) <= 0:
        raise ValueError("The surface is flat or height exceeds float32 precision/range; DRM has no valid roughness support.")
    rms = float(np.sqrt(np.mean(h.astype(float)**2)))
    hc = h.astype(float) - h.mean(dtype=float)
    lx = correlation_length(hc, 1, dx)
    invariant = bool(np.all(h == h[0]))
    # A strictly invariant y direction needs no transverse filtering.
    ly = 0.0 if invariant else correlation_length(hc, 0, dy)
    shape = list(h.shape)
    if invariant:
        h = h[:1].copy()
    filtered = smooth(h, anisotropic_multiplier(h.shape, dx, dy, lx, ly))
    horizon = _periodic_directional_horizon(h, dx, dy, 0.).astype(float)
    exposure = np.zeros(h.shape)
    add_exposure(horizon, exposure, dx, dy, 0., math.tan(math.radians(10)), 1.)
    lo, span = float(h.min()), float(h.max()) - float(h.min())
    centers = lo + (np.arange(160) + .5) * span / 160
    hist = gm_histogram(h, filtered, exposure, dx, dy, lo, span, 160)
    total = float(hist.sum())
    if not np.isfinite(hist).all() or total <= 0:
        raise ValueError("Drag support M0 is nonpositive or nonfinite; a valid ks cannot be calculated.")
    m0 = total / h.size
    dm = float(np.dot(centers, hist) / total)
    h95 = _weighted_quantile(centers, hist, .95)
    km = h95 - dm
    if km <= 0:
        raise ValueError("H95-dM is nonpositive; a valid ks cannot be calculated.")
    params = json.loads(Path(__file__).with_name("parameters.json").read_text())
    moment = params["C_M"] * m0
    ks = float(params["a_R"] * km * np.exp(params["kappa"] * (params["B_s"] - 1 / np.sqrt(moment))))
    if not np.isfinite(ks) or ks <= 0:
        raise ValueError("ks is nonpositive, underflowed, or nonfinite; check the input scale and validity.")
    result = dict(model=params["dataset"], calibration=params["fit"],
                aR=params["a_R"], CM=params["C_M"],
                eta=.95, theta_deg=10, height_bins=160, boundary="periodic",
                flow=flow, shape_flow_aligned=shape, dx_flow=dx, dy_flow=dy,
                krms=rms, Lx=lx, Ly=None if invariant else ly,
                spanwise_invariant=invariant, M0=m0, dM=dm, H95=h95, kM=km,
                mean_exposure=float(exposure.mean()), ks=ks, ks_over_krms=ks/rms)
    result.update(M=moment, kM_over_krms=km/rms, dM_over_krms=dm/rms, H95_over_krms=h95/rms)
    return result



@njit(inline="always")
def _periodic_linear_y(height: np.ndarray, y_pos: float, col: int) -> float:
    ny = height.shape[0]
    y_floor = math.floor(y_pos)
    frac = y_pos - y_floor
    y0 = int(y_floor) % ny
    y1 = (y0 + 1) % ny
    return (1.0 - frac) * height[y0, col] + frac * height[y1, col]


@njit(parallel=True)
def _periodic_directional_horizon(
    height: np.ndarray,
    dx: float,
    dy: float,
    lateral_slope: float,
) -> np.ndarray:
    """Return tan(beta) on sheared coordinates for one lateral direction."""

    ny, nx = height.shape
    horizon = np.zeros((ny, nx), dtype=np.float32)
    for row0 in prange(ny):
        count = 2 * nx
        xfp = np.zeros(count, dtype=np.int64)
        hp = np.empty(count, dtype=np.float64)

        for i in range(count):
            stream_index = i - nx
            col = stream_index % nx
            y_pos = row0 + lateral_slope * (stream_index * dx) / dy
            hp[i] = _periodic_linear_y(height, y_pos, col)

        xfp[0] = 0
        for i in range(1, count):
            j = i - 1
            while True:
                if i != j:
                    slope_ij = max(hp[j] - hp[i], 0.0) / ((i - j) * dx)
                else:
                    slope_ij = 0.0
                if xfp[j] != j:
                    slope_j = max(hp[xfp[j]] - hp[j], 0.0) / ((j - xfp[j]) * dx)
                else:
                    slope_j = 0.0
                if slope_ij < slope_j:
                    j = xfp[j]
                else:
                    if slope_ij > slope_j:
                        xfp[i] = j
                    elif slope_ij == 0.0:
                        xfp[i] = i
                    else:
                        xfp[i] = xfp[j]
                    break

        for i in range(nx, count):
            upstream = xfp[i]
            if upstream != i:
                value = (hp[upstream] - hp[i]) / ((i - upstream) * dx)
                if value > 0.0:
                    horizon[row0, i - nx] = value
    return horizon


def _weighted_quantile(bin_centers: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    total = float(np.sum(weights))
    if total <= 0.0:
        return float("nan")
    cumulative = np.cumsum(weights) / total
    index = int(np.searchsorted(cumulative, quantile, side="left"))
    index = min(max(index, 0), bin_centers.size - 1)
    return float(bin_centers[index])


def axial_correlation(field, axis):
    
    a = field if axis==1 else field.T
    result = np.zeros(a.shape[1])
    for start in range(0,a.shape[0],64):
        f = fft.rfft(np.asarray(a[start:start+64],float),axis=1,workers=2)
        result += fft.irfft(abs(f)**2,n=a.shape[1],axis=1,workers=2).sum(axis=0)
    return result[:a.shape[1]//2+1]/field.size


def anisotropic_multiplier(shape, dx, dy, lx, ly):
    x = gaussian_multiplier((1,shape[1]),dx,dy,lx)[0]
    y = gaussian_multiplier((shape[0],2),dx,dy,ly)[:,0]
    return y[:,None]*x[None,:]


def gaussian_multiplier(shape,dx,dy,length):
    spectra=[]
    for n,spacing in zip(shape,(dy,dx)):
        x=np.minimum(np.arange(n),n-np.arange(n))*spacing
        if length>0:
            kernel=np.exp(-.5*(x/length)**2);kernel/=kernel.sum()
        else:kernel=np.zeros(n);kernel[0]=1.
        spectra.append(fft.fft(kernel).real)
    return spectra[0][:,None]*spectra[1][None,:shape[1]//2+1]


def smooth(field,multiplier):
    transformed=fft.rfft2(np.asarray(field,dtype=float),workers=2);transformed*=multiplier
    return fft.irfft2(transformed,s=field.shape,workers=2)


@njit(parallel=True)
def gm_histogram(h, hl, e, dx, dy, lo, span, bins):
    ny,nx = h.shape
    hist = np.zeros((ny,bins))
    for y in prange(ny):
        for x in range(nx):
            hx=(h[y,(x+1)%nx]-h[y,(x-1)%nx])/(2*dx)
            hy=(h[(y+1)%ny,x]-h[(y-1)%ny,x])/(2*dy)
            lx=(hl[y,(x+1)%nx]-hl[y,(x-1)%nx])/(2*dx)
            ly=(hl[(y+1)%ny,x]-hl[(y-1)%ny,x])/(2*dy)
            if hx<=0 or span<=0: continue
            s=math.hypot(hx,hy); sl=math.hypot(lx,ly)
            a=s/math.sqrt(1+s*s); al=sl/math.sqrt(1+sl*sl)
            c=hx/s if s>0 else 0.; cl=max(lx,0)/sl if sl>0 else 0.
            cp=math.sqrt((a*c*c)*(al*cl*cl))
            j=min(bins-1,max(0,int((h[y,x]-lo)/span*bins)))
            hist[y,j]+=e[y,x]*hx*cp
    return hist.sum(axis=0)


@njit(parallel=True)
def add_exposure(horizon, exposure, dx, dy, slope, tz, weight):
    for y in prange(horizon.shape[0]):
        for x in range(horizon.shape[1]):
            yy = y-slope*x*dx/dy
            y0 = math.floor(yy)
            frac = yy-y0
            beta = ((1-frac)*horizon[int(y0)%horizon.shape[0], x]
                    + frac*horizon[(int(y0)+1)%horizon.shape[0], x])
            b = max(float(beta), 0.)/tz
            exposure[y,x] += weight/math.sqrt(1+b*b)


