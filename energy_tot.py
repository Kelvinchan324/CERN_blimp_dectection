import matplotlib.pyplot as plt
import numpy as np

# MiniPix TimePix 3
# Calibration data provided by ADVACAM with the detector (pag. 4 of G03-W0110 - Calibration_Protocol.pdf)

#  Calibration curve based on 4 parameters (pag. 263 of Jan Jakubek,
#  Precise energy calibration of pixel detector working in time-over-threshold mode,
#  Nuclear Instruments and Methods in Physics Research Section A: Accelerators, Spectrometers, Detectors and Associated Equipment,
#  Volume 633, Supplement 1,
#  2011,
#  Pages S262-S266,)

# Coefficients of the calibration
a = 2.100
b = 15.903
c = 23.483
t = 1.967

# Threshold
energy_threshold = 3  #(kEV)

# Energy vector (kEV)
x = np.arange(energy_threshold, 81)



tot = a*x + b - c/(x - t)
plt.title('Energy vs ToT')
plt.plot(x, tot)

plt.xlabel('Energy (kEV)')
plt.ylabel('Time-over-threshold (ToT)')
plt.show()

# converting the energy into dose
dose = tot * 0.1  # assuming a conversion factor of 0.1 (arbitrary value)
plt.title('Dose vs ToT')
plt.plot(tot, dose)

plt.xlabel('Time-over-threshold (ToT)')
plt.ylabel('Dose')
plt.show()

