import numpy as np
import multiprocessing as mp
import tqdm
from utils import dataLoader

##################
##CUSTOM CLASSES##
##################
#An event consists of an origin and one or more tracks. In most cases, we have only one track per
#event. For things like thermal neutron capture on 6Li, or radiogenic decays, multiple tracks can
#be a part of the event.
class Event():
  def __init__(self,origin,source):
    self.origin = origin #is in nm
    self.source = source
    self.tracks = []
    self.event_id = None #Assigned globally after all sources are merged

class Track():
  def __init__(self,pdg,direction,energy_MeV,start_point,
               recoil_index,damage_index,attachment_index,
               potential_vacancy,target_Z,is_interrupted,end_energy_MeV,g4_end_point,
               owner_pdg,owner_energy_MeV,owner_start_point,owner_direction):
    self.track_id = None #Assigned globally after all sources are merged
    self.recoil_index = recoil_index #Independent ion in the G4 recoilTree that owns this segment, used for labels
    self.owner_pdg = owner_pdg #PDG of the owning ion (e.g. alpha, triton, scattered host)
    self.owner_energy_MeV = owner_energy_MeV #Initial energy of the owning ion
    self.owner_start_point = owner_start_point #[x,y,z], in nm, where the owning ion started, placed like the tracks
    self.owner_direction = owner_direction #Initial direction of the owning ion
    self.damage_index = damage_index #Index of this segment within its G4 event
    self.attachment_index = attachment_index #damage_index of the interrupted segment this one hangs from, -1 if none

    self.potential_vacancy = potential_vacancy #A lattice site is left empty where this segment starts
    self.target_Z = target_Z #Z of the atom that left that site, -1 if potential_vacancy is false
    self.is_interrupted = is_interrupted #G4 ended this segment early (in-flight reaction or decay)
    self.end_energy_MeV = end_energy_MeV #Energy where G4 ended the segment, only meaningful if is_interrupted
    self.g4_end_point = g4_end_point #[x,y,z], in nm, where G4 ended the segment, only meaningful if is_interrupted

    self.pdg = pdg #0 for a standalone vacancy
    self.direction = direction
    self.energy_MeV = energy_MeV
    self.start_point = start_point #[x,y,z], in nm
    self.end_point = None #[x,y,z], in nm. The PKA endpoint, set in trackSampler once the TRIM track is placed

####################
##GLOBAL VARIABLES##
####################
#When running multithreaded, each instance gets its own copy of these variable
global_sampled_locs = None
global_recoil_data = None
global_sampled_event_ids = None
global_source_name = None
global_owner_data = None

############################################
##MAIN FUNCTION CALLED TO GENERATE RECOILS##
############################################
def genRecoils(config):
  #Region to sample event origins in, shared by all sources
  sampling_region = getSamplingBounds(config)

  recoils = []
  for sourceName,sourceParams in config["sources"].items():
    if sourceParams["type"] == "radiogenic":
      #TODO: This needs to select the appropriate number of events for radiogenic decay chains, based on 
      #sample age
      #source_recoils = genRadiogenicRecoils(sourceName,sourceParams,config) 
      print("TODO")
      source_recoils = []
    else:
      source_recoils = genSourceRecoils(sourceName,sourceParams,sampling_region,config)

    recoils.extend(source_recoils)

  assignGlobalIDs(recoils)
  return recoils, sampling_region


def genSourceRecoils(sourceName,sourceParams,sampling_region,config):
  #Load damage tree into memory, one row per damage segment
  data = dataLoader.loadDamageTree(sourceParams["filename"])

  #Load recoil tree for the ion that owns each segment, sorted by historyNum then recoilIndex so owners can be looked up by index
  recoil_data = dataLoader.loadRecoilTree(sourceParams["filename"])
  recoil_sort = np.lexsort((recoil_data["recoilIndex"], recoil_data["historyNum"]))
  recoil_data = {key: val[recoil_sort] for key, val in recoil_data.items()}


  #Determine how many events to sample in the sampling region
  n_events = int(round(sourceParams["events_per_cm3_per_day"]*sampling_region["volume_cm3"]*sourceParams["run_time_days"]))
  print(f'{sourceName}: Generating {n_events} events from {sourceParams["run_time_days"]} days')

  #Sample event IDs with replacement from the events in the file
  unique_event_ids = np.unique(data["historyNum"])
  sampled_event_ids = np.random.choice(unique_event_ids, size=n_events, replace=True)

  #Pre-sample event origins uniformly throughout the sampling region
  if sourceParams["sampling"]=="uniform":
    bounds_nm = sampling_region["bounds_nm"]
    sampled_xs = np.random.uniform(bounds_nm[0][0], bounds_nm[0][1], size=n_events)
    sampled_ys = np.random.uniform(bounds_nm[1][0], bounds_nm[1][1], size=n_events)
    sampled_zs = np.random.uniform(bounds_nm[2][0], bounds_nm[2][1], size=n_events)
  else:
    #TODO
    print("Additional sampling options not yet specified, only 'uniform' allowed")
    import sys
    sys.exit()
  sampled_locs = [sampled_xs,sampled_ys,sampled_zs]
  
  #Ensure data is sorted by historyNum, then damageIndex within each event. Attached segments always come after the segment they hang from
  sort_indices = np.lexsort((data["damageIndex"], data["historyNum"]))
  data = {key: val[sort_indices] for key, val in data.items()}

  print(f"{sourceName}: Generating recoils")
  tasks = range(n_events)
  with mp.Pool(processes=config["nThreads"],initializer=initEventSampler,initargs=(sourceName,sampled_locs,data,recoil_data,sampled_event_ids),) as pool:
    results = list(tqdm.tqdm(pool.imap_unordered(eventSampler, tasks, chunksize=10),total=n_events))

  events = []
  for res in results:
    if not res is None:
      events.append(res)
  return events

#TODO
def genRadiogenicRecoils(sourceName,sourceParams,config):
  return []

#################
##EVENT SAMPLER##
#################
def initEventSampler(sourceName,sampled_locs,data,recoil_data,sampled_event_ids):
  global global_source_name,global_sampled_locs,global_recoil_data,global_owner_data,global_sampled_event_ids
  global_source_name = sourceName
  global_sampled_locs = sampled_locs
  global_recoil_data = data
  global_owner_data = recoil_data
  global_sampled_event_ids = sampled_event_ids
  
def eventSampler(idx):
  source_name = global_source_name
  sampled_xs = global_sampled_locs[0]
  sampled_ys = global_sampled_locs[1]
  sampled_zs = global_sampled_locs[2]
  valid_data = global_recoil_data
  sampled_event_ids = global_sampled_event_ids
  tracks = []

  #Origin was pre-sampled uniformly throughout the sampling region
  origin = [sampled_xs[idx], sampled_ys[idx], sampled_zs[idx]]

  #Get the start and end indices for this event within valid_data
  start = np.searchsorted(valid_data["historyNum"], sampled_event_ids[idx], side='left')
  end = np.searchsorted(valid_data["historyNum"], sampled_event_ids[idx], side='right')

  owner_data = global_owner_data
  #This event's rows in the recoil tree. Rows are in recoilIndex order, so an owner is owner_start + recoilIndex
  owner_start = np.searchsorted(owner_data["historyNum"], sampled_event_ids[idx], side='left')

  for track_idx in range(start,end):
    #Place track at origin + its offset from the event's first recoil
    start_point = [origin[0] + valid_data["x_nm"][track_idx] - valid_data["x_nm"][start],
                   origin[1] + valid_data["y_nm"][track_idx] - valid_data["y_nm"][start],
                   origin[2] + valid_data["z_nm"][track_idx] - valid_data["z_nm"][start]]

    #G4 end point, placed the same way. Only meaningful for interrupted segments
    g4_end_point = [origin[0] + valid_data["endX_nm"][track_idx] - valid_data["x_nm"][start],
                    origin[1] + valid_data["endY_nm"][track_idx] - valid_data["y_nm"][start],
                    origin[2] + valid_data["endZ_nm"][track_idx] - valid_data["z_nm"][start]]

    #Owning ion, placed with the same offset as the tracks
    owner_row = owner_start + valid_data["recoilIndex"][track_idx]
    owner_start_point = [origin[0] + owner_data["x_nm"][owner_row] - valid_data["x_nm"][start],
                         origin[1] + owner_data["y_nm"][owner_row] - valid_data["y_nm"][start],
                         origin[2] + owner_data["z_nm"][owner_row] - valid_data["z_nm"][start]]
    
    #Create track object
    t = Track(
        pdg=valid_data["pdgCode"][track_idx],
        direction=[valid_data["u"][track_idx],valid_data["v"][track_idx],valid_data["w"][track_idx]],
        energy_MeV=valid_data["KE_MeV"][track_idx],
        start_point=start_point,
        recoil_index=valid_data["recoilIndex"][track_idx],
        damage_index=valid_data["damageIndex"][track_idx],
        attachment_index=valid_data["attachmentSegmentIndex"][track_idx],
        potential_vacancy=valid_data["potentialVacancy"][track_idx],
        target_Z=valid_data["targetZ"][track_idx],
        is_interrupted=valid_data["isInterrupted"][track_idx],
        end_energy_MeV=valid_data["endKE_MeV"][track_idx],
        g4_end_point=g4_end_point,
        owner_pdg=owner_data["pdgCode"][owner_row],
        owner_energy_MeV=owner_data["KE_MeV"][owner_row],
        owner_start_point=owner_start_point,
        owner_direction=[owner_data["u"][owner_row],owner_data["v"][owner_row],owner_data["w"][owner_row]]
    )
    tracks.append(t)

  #Fill events, skip if tracks is empty
  if tracks:
    ev = Event(origin=origin, source=source_name)
    ev.tracks = tracks
    return ev
  else:
    return None

#Assign globally unique event and track IDs across all sources
def assignGlobalIDs(recoils):
  event_id = 1
  track_id = 1
  for ev in recoils:
    ev.event_id = event_id
    event_id += 1
    for t in ev.tracks:
      t.track_id = track_id
      track_id += 1

#Compute the region to sample event origins in: the FOV expanded on every side by the longest track reach plus a PSF margin
#The FOV runs from 0 to its full extent in each axis, so the pixel/frame grid starts at the FOV corner
def getSamplingBounds(config,n_psf_sigmas=5.):
  #Highest recoil energy for each PDG across all sources
  max_energies_by_pdg = {}
  for sourceParams in config["sources"].values():
    #TODO: Radiogenic sources are not generated yet, so they don't contribute to the reach
    if sourceParams["type"] == "radiogenic":
      continue
    source_max_energies = dataLoader.loadMaxEnergiesByPDG(sourceParams["filename"])
    for pdg,energy in source_max_energies.items():
      max_energies_by_pdg[pdg] = max(energy, max_energies_by_pdg.get(pdg, 0.))

  #Longest distance any vacancy lands from its track start, computed using TRIM tracks
  max_reach_nm = dataLoader.loadMaxTrackReach(config["trim_params"]["trim_folder"],max_energies_by_pdg,config["trim_params"]["energy_precision_frac"])

  #Buffer is the reach plus a PSF margin of n_psf_sigmas of the largest PSF sigma
  mesoSPIM_params = config["mesoSPIM_params"]
  largest_psf_sigma_nm = max(mesoSPIM_params["psf_sigma_xy_nm"],mesoSPIM_params["psf_sigma_z_nm"])
  psf_margin_nm = n_psf_sigmas*largest_psf_sigma_nm
  buffer_nm = max_reach_nm + psf_margin_nm

  #FOV extent. image_size_pixels is (y,x)
  pixel_size_nm = mesoSPIM_params["pixel_size_um"]/mesoSPIM_params["magnification"]*1000.
  fov_x_nm = mesoSPIM_params["image_size_pixels"][1]*pixel_size_nm
  fov_y_nm = mesoSPIM_params["image_size_pixels"][0]*pixel_size_nm
  fov_z_nm = mesoSPIM_params["num_slices_z"]*mesoSPIM_params["slice_depth_um"]*1000.

  bounds_nm = [[-buffer_nm, fov_x_nm+buffer_nm],
               [-buffer_nm, fov_y_nm+buffer_nm],
               [-buffer_nm, fov_z_nm+buffer_nm]]
  volume_cm3 = 1.
  for low,high in bounds_nm:
    volume_cm3 *= (high-low)*1e-7 #nm to cm

  print(f"Sampling region: max track reach {max_reach_nm*1e-3:.1f} um, buffer {buffer_nm*1e-3:.1f} um, volume {volume_cm3:.3e} cm3")
  return {"bounds_nm":bounds_nm,
          "volume_cm3":volume_cm3,
          "fov_nm":[fov_x_nm,fov_y_nm,fov_z_nm],
          "max_reach_nm":max_reach_nm,
          "psf_margin_nm":psf_margin_nm,
          "buffer_nm":buffer_nm}

