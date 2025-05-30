## mesoSPIM_sim.py
Goal is to generate simulated mesoSPIM images using MC and TRIM simulations. 

Currently using ROOT files for MC input and TRIM libraries, outputting in numpy format (similar to real data).

MC inputs are the file, the length of the run in real time they correspond to, and a label.

Plan to have default mesoSPIM parameters tied to the new camera, but will include previous camera pars as well.

---
## TODO
* Finish JSON loading, input checking - need to add crystal exposure (as opposed to camera exposure) time parameter
* MC/TRIM data loading
* Vectorize existing track rotation code for speed-up
* Voxelize tracks after rotation
* Implement PSF following Pat's method and Gabriela's notes
* Implement camera noise
* Test out different fudge factors for # CCs per vacancy--maybe implement a dE/dX dependence
* Attenuation scaling (Beer's law?)
* Implement different plotting options
* Test out with old camera settings
* Output writer
* Future add-ons: optical photon simulation map, spatially-dependent PSF, other output/input formats