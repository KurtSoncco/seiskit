"""Surface geometry for the Sobol spatial campaign.

x = 0 is the west end of the 2000 m variable zone. Surface stations are
every 2 m. The measurement window drops 100 m at each end, so the analysed
line is x = 100 m to x = 1900 m. That 1800 m line is two 900 m apertures,
100–1000 m and 1000–1900 m. Autocorrelation lags are taken on the measurement
window out to 900 m, which is half of that window.
"""

DX_M = 2.0
ZONE_M = 2000.0
INSET_M = 100.0
MEASURE_X0_M = INSET_M
MEASURE_X1_M = ZONE_M - INSET_M
APERTURE_M = 900.0
N_LAGS = int(APERTURE_M / DX_M)
RHO_LEVEL = 0.05
