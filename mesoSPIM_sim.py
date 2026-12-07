import sys
import os
os.environ["OMP_NUM_THREADS"] = '1'
import multiprocessing as mp
import numpy as np
import h5py
from utils import configLoader, recoilGenerator, trimTrackAssigner, trackGenerator, imageGenerator, plotUtils, plotHistUtils

if __name__ == "__main__":
  #mp.set_start_method("spawn", force=True)

  #Pass in config file - all this does is check input is valid
  configFilename = sys.argv[1]
  config = configLoader.loadConfig(configFilename)
  print("Loaded config!")

  #Diagnostic plots go in plots/<config name>/ in the current folder, so different configs don't overwrite each other
  configName = os.path.splitext(os.path.basename(configFilename))[0]
  plotFolder = os.path.join("plots", configName)
  os.makedirs(plotFolder, exist_ok=True)

  ##############################################################
  ##Generate our expected particle recoils based on simulation##
  ##############################################################
  #Get list of tracks to generate
  recoils, sampling_region = recoilGenerator.genRecoils(config)

  #Weight per event so the diagnostic histograms are per cm3 per day: each source covers the sampling volume for its run time
  source_weights = {name: 1./(sampling_region["volume_cm3"]*params["run_time_days"]) for name,params in config["sources"].items()}
  plotHistUtils.plotOwnerEnergies(recoils,source_weights,os.path.join(plotFolder,"ion_energies.png"))

  #########################################################
  ##Assign unique TRIM track indices to each recoil track##
  #########################################################
  trimTrackAssigner.getTrimTrackIDs(recoils,config)
  import collections
  print(collections.Counter((int(t.pdg), bool(t.trim_index >= 0)) for ev in recoils for t in ev.tracks))
  print("distinct 7Li energies:", np.unique([t.energy_MeV for ev in recoils for t in ev.tracks if t.pdg == 1000030070]))

  ################################################################################
  ##Sample TRIM tracks to generate list of vacancy coords, nVacancies, track IDs##
  ################################################################################
  vacancies, truth = trackGenerator.getTracks(recoils, sampling_region, config)
  #TEST: find vacancies far outside any physical position
  far = np.max(np.abs(np.stack([vacancies["xs_nm"], vacancies["ys_nm"], vacancies["zs_nm"]], axis=1)), axis=1) > 1e8 #100 mm
  print("Unbinned z range (um):", vacancies["zs_nm"].min()*1e-3, vacancies["zs_nm"].max()*1e-3)
  print("Vacancies beyond 100 mm:", np.sum(far))
  bad_ids = np.unique(vacancies["track_ids"][far])
  for tid in bad_ids:
    i = np.searchsorted(truth["track_ids"], tid)
    print(f"  track {tid}: event {truth['event_ids'][i]}, pdg {truth['pdgs'][i]}, E {truth['energies_MeV'][i]:.4g} MeV, start {truth['start_points_nm'][i]}, nVacs far {np.sum(vacancies['track_ids'][far]==tid)}")
  for ev in recoils:
    if ev.event_id in set(truth["event_ids"][np.searchsorted(truth["track_ids"], bad_ids)]):
      for t in ev.tracks:
        print(f"    event {ev.event_id} dmg {t.damage_index} pdg {t.pdg} E {t.energy_MeV:.4g} attach {t.attachment_index} interrupted {t.is_interrupted} endE {t.end_energy_MeV:.4g} trim {t.trim_index}")

  #TEST color centers
  centers = trackGenerator.formColorCenters(vacancies, config)
  print("Tracks with >=1 center:", len(np.unique(centers["track_ids"])), "of", len(truth["track_ids"]))

  print("Vacancy Z counts:", dict(zip(*np.unique(vacancies["Zs"], return_counts=True))))

  #Diagnostic histograms, saved to the current folder. They use every vacancy, ignoring the FOV
  plotHistUtils.plotVacanciesPerOwner(vacancies,truth,source_weights,os.path.join(plotFolder,"vacancies_per_ion.png"))
  plotHistUtils.plotOwnerProfiles(vacancies,truth,source_weights,os.path.join(plotFolder,"ion_profiles_per_ion.png"),os.path.join(plotFolder,"ion_profiles_rate.png"))

  #Bin onto the vacancy grid for the PSF step
  vacancies = trackGenerator.binVacancies(vacancies,sampling_region,config)

  print(f"{len(recoils)} events, {len(vacancies['xs_nm'])} vacancy entries, {len(truth['track_ids'])} tracks with vacancies")
  
  print(f"z range of entries: {vacancies['zs_nm'].min()*1e-3:.1f} to {vacancies['zs_nm'].max()*1e3:.1f} um")
  print("Tracks with vacancies by PDG:", dict(zip(*np.unique(truth["pdgs"], return_counts=True))))

  ##################################
  ##Generate the mesoSPIM frames##
  ##################################
  images = imageGenerator.generateMesoSPIMImages(vacancies,config)
  print(f"Generated {images.shape[0]} frames of {images.shape[1]}x{images.shape[2]} pixels")
  
  imageGenerator.writeMesoSPIMImages(images,config,config["output_filename"])