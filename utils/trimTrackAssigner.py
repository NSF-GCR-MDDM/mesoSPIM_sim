import os
import h5py
import numpy as np
from utils import dataLoader

def getTrimIndices(path,efficiency_path,pdg,energies,energy_precision_frac):
  #Recoil energies to find TRIM tracks for. Output indices stay in this same order
  recoil_energies = np.asarray(energies)
  #Default to -1, meaning no TRIM track for this recoil
  trim_indices = np.full(len(recoil_energies), -1, dtype=np.int64)

  #Apply efficiency curve to decide which recoils produce vacancies. Above the curve, efficiency is 1
  curve_energies_MeV, curve_efficiencies = dataLoader.loadEfficiencyCurve(efficiency_path)
  efficiencies = np.interp(recoil_energies, curve_energies_MeV, curve_efficiencies, right=1.0)
  keep_mask = np.random.uniform(size=len(recoil_energies)) < efficiencies

  #Open TRIM file, get ionEnergy_eV column
  with h5py.File(path, 'r') as f:
    trim_energies = f["ionEnergy_eV"][:] / 1e6  # Convert to MeV

    #Find the indices to sort trim energies, sort
    trim_sorted_idx = np.argsort(trim_energies)
    trim_energies_sorted = trim_energies[trim_sorted_idx]

    #Now we need to do our searchsorted and chose our index in that range
    lower_bounds = np.searchsorted(trim_energies_sorted, recoil_energies*(1. - energy_precision_frac), side='left')
    upper_bounds = np.searchsorted(trim_energies_sorted, recoil_energies*(1. + energy_precision_frac), side='right')

    #Warn if any recoils are above the highest energy TRIM track
    if recoil_energies.max() > trim_energies_sorted[-1]:
      print(f"Warning: for {pdg} recoils highest energy is {recoil_energies.max()} MeV but tracks only found up to {trim_energies_sorted[-1]} MeV!")

    #Warn if any recoils passed the efficiency cut but are below the lowest energy TRIM track, since they silently get no track
    below_library = keep_mask & (recoil_energies < trim_energies_sorted[0])
    if np.any(below_library):
      print(f"Warning: for {pdg}, {np.sum(below_library)} recoils passed efficiency but are below the lowest TRIM track ({trim_energies_sorted[0]*1e6:.1f} eV)!")
      
    #Skip recoils that failed efficiency or have no TRIM track in their energy window
    valid_energy_mask = upper_bounds > lower_bounds
    valid = keep_mask & valid_energy_mask
    sampled_indices =  np.random.randint(lower_bounds[valid],upper_bounds[valid])

    #Return correct trim indices, -1 where no TRIM track is assigned
    trim_indices[valid] = trim_sorted_idx[sampled_indices]
    return trim_indices

def getTrimTrackIDs(recoils,config):
  #Get trim and efficiency folders. Files are named <pdg>.h5 and <pdg>.csv
  trimFolder = config["trim_params"]["trim_folder"]
  efficiencyFolder = config["trim_params"]["efficiency_folder"]

  #Dict for storing energies we need to sample trim tracks for, and counts for later re-associating with the TRIM tracks
  energies_to_sample = {} #One list for each PDG
  lookup_dict = {} #Indexed by (evID,trackID), contains the entry index in the array of energies for this track's pdg code

  for iev,ev in enumerate(recoils):
    for itrack,track in enumerate(ev.tracks):
      #Standalone vacancies (pdg 0) have no TRIM track, they're placed directly in trackSampler
      if track.pdg == 0:
        continue
      pdg_str = str(track.pdg)
      if pdg_str not in energies_to_sample:
        energies_to_sample[pdg_str] = []
      energies_to_sample[pdg_str].append(track.energy_MeV)
      lookup_dict[(iev,itrack)] = len(energies_to_sample[pdg_str])-1
        
  #Get indices of those energies in each trim file. If no TRIM file exists for a PDG, warn and mark all its tracks -1
  trim_indices = {}
  for pdg,energies in energies_to_sample.items():
    trimPath = os.path.join(trimFolder,pdg+".h5")
    efficiencyPath = os.path.join(efficiencyFolder,pdg+".csv")
    if not os.path.exists(efficiencyPath):
      print(f"Warning: no efficiency curve found for {pdg} at {efficiencyPath}, using efficiency of 1")
    if not os.path.exists(trimPath):
      print(f"Warning: no TRIM file found for {pdg} at {trimPath}, skipping {len(energies)} recoils")
      trim_indices[pdg] = np.full(len(energies), -1, dtype=np.int64)
    else:
      trim_indices[pdg] = getTrimIndices(trimPath,efficiencyPath,pdg,energies,config["trim_params"]["energy_precision_frac"])

  #Finally store the index in the trim library in the track. Tracks with no TRIM track keep -1 and are handled in trackSampler
  for iev,ev in enumerate(recoils):
    for itrack,track in enumerate(ev.tracks):
      if track.pdg == 0:
        track.trim_index = -1
        continue
      list_idx = lookup_dict[(iev,itrack)]
      track.trim_index = trim_indices[str(track.pdg)][list_idx]