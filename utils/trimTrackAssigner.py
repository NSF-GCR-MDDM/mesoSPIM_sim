import os
import h5py
import numpy as np
import sys

def getTrimIndices(path,pdg,energies,width_MeV=0.001):
  #For efficiently finding the indices in the trim file, start by sorting the requested energies, retaining the original indices
  recoil_energies = np.asarray(energies)
  #Find the min/max energies we need to find in our trim track library for chosing a track
  min_requested_energy = recoil_energies.min() - width_MeV
  max_requested_energy = recoil_energies.max() + width_MeV

  #Open TRIM file, get ionEnergy_eV column
  with h5py.File(path, 'r') as f:
    trim_energies = f["ionEnergy_eV"][:] / 1e6  # Convert to MeV

    #Find the indices to sort trim energies, sort
    trim_sorted_idx = np.argsort(trim_energies)
    trim_energies_sorted = trim_energies[trim_sorted_idx]

    #TODO later: we could change this to not hard exit and allow the final bin to be used as well
    if min_requested_energy<=trim_energies_sorted[0] or max_requested_energy>=trim_energies_sorted[-1]:
      print(f"Error! Min/max energies in the TRIM sim for {pdg} are: {trim_energies_sorted[0]},{trim_energies_sorted[-1]}")
      print(f"Recoil events were requested with min/max energies of {min_requested_energy},{max_requested_energy} (including widths)")
      sys.exit()

    #Now we need to do our searchsorted and chose our index in that range
    lower_bounds = np.searchsorted(trim_energies_sorted, recoil_energies - width_MeV, side='left')
    upper_bounds = np.searchsorted(trim_energies_sorted, recoil_energies + width_MeV, side='right')
    sampled_indices =  np.random.randint(lower_bounds,upper_bounds)

    #Return correct trim indices
    return trim_sorted_idx[sampled_indices]

def getTrimTrackIDs(recoils,config):
  #Get trim paths
  trimFolder = config["trim_params"]["trim_folder"]
  trimPaths = {}
  for trimFilename in os.listdir(trimFolder):
    if trimFilename.endswith(".h5"):
      pdgCode = trimFilename[:trimFilename.find(".")]
      trimPaths[pdgCode] = os.path.join(trimFolder,trimFilename)

  #Dict for storing energies we need to sample trim tracks for, and counts for later re-associating with the TRIM tracks
  energies_to_sample = {} #One list for each PDG
  lookup_dict = {} #Indexed by (evID,trackID), contains the entry index in the array of energies for this track's pdg code
  for pdg in trimPaths.keys():
     energies_to_sample[pdg] = []

  for iev,ev in enumerate(recoils):
     for itrack,track in enumerate(ev.tracks):
        pdg_str = str(track.pdg)
        energies_to_sample[pdg_str].append(track.energy_MeV)
        lookup_dict[(iev,itrack)] = len(energies_to_sample[pdg_str])-1
        
  #Get indices of those energies in each trim file 
  trim_indices = {}
  for pdg,energies in energies_to_sample.items():
     if len(energies)>0:
       trim_indices[pdg] = getTrimIndices(trimPaths[pdg],pdg,energies)

  #Finally store the index in the trim library in the track
  for iev,ev in enumerate(recoils):
     for itrack,track in enumerate(ev.tracks):
       list_idx = lookup_dict[(iev,itrack)]
       track.trim_index = trim_indices[str(track.pdg)][list_idx]