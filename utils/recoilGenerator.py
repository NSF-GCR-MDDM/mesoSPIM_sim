import numpy as np
import uproot as up
import h5py
import os
import sys
import multiprocessing as mp
from multiprocessing.pool import ThreadPool
import tqdm

#An event consists of an origin and one or more steps. Each step can have multiple particles.
#In most cases, we will only have one step per event. An example where this is more complicated
#is radiogenic backgrounds, where we have multiple pairs of particles emitted from different portions
#of the decay chain. Each segment consists of all particles emitted from a particular point
class Event():
  def __init__(self,origin,source):
    self.origin = origin #is in nm
    self.source = source
    self.tracks = []

class Track():
  def __init__(self,track_id,parent_track_id,pdg,u,v,w,energy_MeV):
    self.track_id = track_id
    self.parent_track_id = parent_track_id
    self.pdg = pdg
    self.u = u
    self.v = v
    self.w = w
    self.energy_MeV = energy_MeV

global_isotope = None
global_sampled_xs = None
global_sampled_ys = None
global_sampled_zs = None
global_valid_data = None
global_sampled_event_ids = None

#####################
##RADIIOGENIC STUFF##
#####################
def initRadiogenicEventSampler(isotope,sampled_xs,sampled_ys,sampled_zs,valid_data,sampled_event_ids):
  global global_isotope,global_sampled_xs,global_sampled_ys,global_sampled_zs,global_valid_data,global_sampled_event_ids
  global_isotope = isotope
  global_sampled_xs = sampled_xs
  global_sampled_ys = sampled_ys
  global_sampled_zs = sampled_zs
  global_valid_data = valid_data
  global_sampled_event_ids = sampled_event_ids

def radiogenicEventSampler(idx):
  isotope = global_isotope
  sampled_xs = global_sampled_xs
  sampled_ys = global_sampled_ys
  sampled_zs = global_sampled_zs
  valid_data = global_valid_data
  sampled_event_ids = global_sampled_event_ids
  tracks = []

  #Sample origin uniformly throughout xtal
  origin = [sampled_xs[idx], sampled_ys[idx], sampled_zs[idx]]

  #Get the start and end indices for this event within valid_data
  start = np.searchsorted(valid_data["event_id"], sampled_event_ids[idx], side='left')
  end = np.searchsorted(valid_data["event_id"], sampled_event_ids[idx], side='right')

  for track_idx in range(start,end):
    #Create track object
    t = Track(
        track_id=valid_data["track_id"][track_idx],
        parent_track_id=valid_data["parent_track_id"][track_idx],
        pdg=valid_data["pdg"][track_idx],
        u=valid_data["u"][track_idx],
        v=valid_data["v"][track_idx],
        w=valid_data["w"][track_idx],
        energy_MeV=valid_data["KE_MeV"][track_idx]
    )
    tracks.append(t)

  #Fill events, skip if tracks is empty
  if tracks:
    ev = Event(origin=origin, source=isotope)
    ev.tracks = tracks
    return ev
  else:
    return None
    
def getRadiogenicRecoils(isotope,config):
  #Open h5 file
  folder = config["radiogenic_sources"]["decay_data_folder"]
  h5File = h5py.File(os.path.join(folder,isotope+".h5"),"r")
  isotope_params = config["radiogenic_sources"]["isotopes"][isotope]

  #Calculate the sample age in seconds, for comparing with the decay times
  sample_age_seconds = 365.25*24*3600*config["radiogenic_sources"]["sample_age_years"]

  #Determine how many events to sample
  crystal_x = config["crystal_dims_cm"][0]
  crystal_y = config["crystal_dims_cm"][1]
  crystal_z = config["crystal_dims_cm"][2]
  crystal_volume = crystal_x*crystal_y*crystal_z
  crystal_weight_g = crystal_volume*config["material_density"]
  mass_isotope_g = crystal_weight_g * isotope_params["PPM"]/1.e6
  nps = int(round(mass_isotope_g/isotope_params["atomic_weight_grams"]))

  #Load h5 into memory
  data = {key: h5File[key][:] for key in h5File.keys()}
  h5File.close()

  #NPS is an insanely large number. We calculate the effective number of decaying particles by applying a mask,
  #then calculating fraction that decay and multiplung nps by that fraction
  #Get unique event ids
  unique_event_ids = np.unique(data["event_id"][:])
  #Filter to only the decays that occur within sample_age. Get the unique event IDs here
  time_mask = data["time_sec"][:] <= sample_age_seconds
  valid_data = {key: val[time_mask] for key, val in data.items()}
  unique_decay_ids = np.unique(valid_data["event_id"][:])
  print(f'You are only sampling using {len(unique_decay_ids)} tracks')
  decay_frac = len(unique_decay_ids)/float(len(unique_event_ids))
  effective_nps = int(round(nps*decay_frac))
  print(f'In {config["radiogenic_sources"]["sample_age_years"]} years we expect {effective_nps} decays in this sample')
  sampled_event_ids = np.random.choice(unique_decay_ids, size=effective_nps, replace=True)

  #Pre-sample NPS locations uniformlythough throughout the xtal
  crystal_x_nm = crystal_x*1e7 #Convert cm to nm
  crystal_y_nm = crystal_y*1e7
  crystal_z_nm = crystal_z*1e7
  sampled_xs = np.random.uniform(-crystal_x_nm/2., crystal_x_nm/2, size=effective_nps)
  sampled_ys = np.random.uniform(-crystal_y_nm/2., crystal_y_nm/2, size=effective_nps)
  sampled_zs = np.random.uniform(-crystal_z_nm/2, crystal_z_nm/2, size=effective_nps)

  #Optimization--ensure valid_data is sorted by event ID, then by track_id 
  sort_indices = np.lexsort((valid_data["track_id"], valid_data["event_id"]))
  valid_data = {key: val[sort_indices] for key, val in valid_data.items()}

  print("Generating recoils")
  tasks = range(effective_nps)
  with mp.Pool(processes=mp.cpu_count()-3,initializer=initRadiogenicEventSampler,initargs=(isotope,sampled_xs,sampled_ys,sampled_zs,valid_data,sampled_event_ids),) as pool:
    results = list(tqdm.tqdm(pool.imap_unordered(radiogenicEventSampler, tasks, chunksize=10),total=effective_nps))

  events = []
  for res in results:
    if not res is None:
      events.append(res)
  return events

#Need to reimplement this using our new structure
def externalEventSamples(sourceName,sourceParams,config):
  return []