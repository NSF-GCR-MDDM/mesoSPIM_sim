from numba import njit
import numpy as np
import multiprocessing
import tqdm
import uproot as up
from . import treeUtils, dataLoader
import matplotlib.pyplot as plt

class TrackObj:
  def __init__(self,*,eventID,trackID,pdgCode,sourceSim,
               origin_x_nm,origin_y_nm,origin_z_nm,
               recoil_energy_MeV,
               u,v,w,
              track_xs_nm,track_ys_nm,track_zs_nm,track_nVacancies):
    
    self.eventID=eventID
    self.trackID=trackID
    self.pdgCode = pdgCode
    self.sourceSim = sourceSim
    self.origin_x_nm = origin_x_nm
    self.origin_y_nm = origin_y_nm
    self.origin_z_nm = origin_z_nm
    self.recoil_energy_MeV = recoil_energy_MeV
    self.u = u
    self.v = v
    self.w = w
    self.track_xs_nm = track_xs_nm
    self.track_ys_nm = track_ys_nm
    self.track_zs_nm = track_zs_nm
    self.track_nVacancies = track_nVacancies

  def offset_inplace(self):
      self.track_xs_nm = self.track_xs_nm + self.origin_x_nm
      self.track_ys_nm = self.track_ys_nm + self.origin_y_nm
      self.track_zs_nm = self.track_zs_nm + self.origin_z_nm

  def clip_to_image(self, xmin_nm, xmax_nm, ymin_nm, ymax_nm, zmin_nm, zmax_nm):
      mask = ((self.track_xs_nm >= xmin_nm) & (self.track_xs_nm < xmax_nm) &
              (self.track_ys_nm >= ymin_nm) & (self.track_ys_nm < ymax_nm) &
              (self.track_zs_nm >= zmin_nm) & (self.track_zs_nm < zmax_nm))
      if np.count_nonzero(mask) == 0:
          return False  # No points left, skip this track
      self.track_xs_nm = self.track_xs_nm[mask]
      self.track_ys_nm = self.track_ys_nm[mask]
      self.track_zs_nm = self.track_zs_nm[mask]
      self.track_nVacancies = self.track_nVacancies[mask]
      return True  # Track survived

  def calc_track_length(self):
    dx = np.diff(self.track_xs_nm)
    dy = np.diff(self.track_ys_nm)
    dz = np.diff(self.track_zs_nm)
    segment_lengths_nm = np.sqrt(dx**2 + dy**2 + dz**2)
    self.trackLength_nm = segment_lengths_nm.sum()
                 
################
##TRIM SAMPLER##
################
#Samples TRIM simulation file to pull up tracks within energy_width_MeV of the MC particles energy
def get_trim_indices(trimSim,mc_energies_MeV,energy_width_MeV=0.002):
  sampledIndices = []
  if trimSim["isSorted"]:
    # Vectorized window boundaries for efficiency
    E_lows = mc_energies_MeV - energy_width_MeV
    E_highs = mc_energies_MeV + energy_width_MeV

    # Get bounds encapsulating energy +- energy_width_MeV for all events
    i_starts = np.searchsorted(trimSim["energies_MeV"], E_lows, side="left")
    i_ends   = np.searchsorted(trimSim["energies_MeV"], E_highs, side="right")

    # Loop through energies window ranges
    for idx,energy in enumerate(mc_energies_MeV):
      # No matching TRIM event
      if i_starts[idx] >= i_ends[idx]:
        print(f"No trim energy found for TRIM file for {trimSim['pdgCode']} at {energy} MeV")
        sampledIndices.append(None)
        continue

      # Get a random entry within bounds
      i = np.random.randint(i_starts[idx], i_ends[idx])
      sampledIndices.append(i)
  else:
    # Loop through MC energies:
    for energy in mc_energies_MeV:
      # Get indices within energy +- energy_width_MeV
      indices = np.where((trimSim["energies_MeV"] >= energy - energy_width_MeV) &
                         (trimSim["energies_MeV"] <= energy + energy_width_MeV))[0]
      # No matching TRIM event
      if indices.size == 0:
        print(f"No trim energy found for TRIM file for {trimSim['pdgCode']} at {energy} MeV")
        sampledIndices.append(None)
        continue
      # Get a random entry within bounds
      i = np.random.choice(indices)
      sampledIndices.append(i)

  return sampledIndices

def get_trim_tracks(trimSim, indices):
    return {
      "xs_nm":            [trimSim["xs_nm"][i] for i in indices],
      "ys_nm":            [trimSim["ys_nm"][i] for i in indices],
      "zs_nm":            [trimSim["zs_nm"][i] for i in indices],
      "nVacancies":       [trimSim["nVacs"][i] for i in indices],
      "energies":         [trimSim["energies_MeV"][i] for i in indices],
      "displacedAtoms_Z": [trimSim["displacedAtoms_Z"][i] for i in indices],
    }

###########################
##OPTICAL TRACK GENERATOR##
###########################
#Takes a track and generates a pseudo-optical track. Right now has hard-coded in configuration for LiF. TODO: make more general, edited by config file
def genOpticalTrack(xs,ys,zs,displacedAtoms_Z,spacing_nm =  0.4):
  if xs.size==0:
    return np.array([]),np.array([]),np.array([]),np.array([])

  #First restrict to Fluorine vacancies
  optical_mask = displacedAtoms_Z==9
  xs=xs[optical_mask]
  ys=ys[optical_mask]
  zs=zs[optical_mask]
  '''
  #Cluster points at lattice sites
  ixs = np.rint(xs / spacing_nm).astype(np.int64)
  iys = np.rint(ys / spacing_nm).astype(np.int64)
  izs = np.rint(zs / spacing_nm).astype(np.int64)

  #Cluster
  clusted_sites = np.column_stack((ixs,iys,izs))
  unique_sites,original_indices,counts = np.unique(clusted_sites,axis=0,return_index=True,return_counts=True)

  #Put back in original order
  order = np.argsort(original_indices, kind="stable")
  unique_sites = unique_sites[order]
  counts = counts[order]

  #Unpack track arrays
  xs = (unique_sites[:, 0]).astype(np.float32)
  ys = (unique_sites[:, 1]).astype(np.float32)
  zs = (unique_sites[:, 2]).astype(np.float32)

  #Limit to optically active sites
  optical_mask = (counts==2)
  if np.count_nonzero(optical_mask) == 0:
    return np.array([]),np.array([]),np.array([]),np.array([])
     
  xs = xs[optical_mask]*spacing_nm
  ys = ys[optical_mask]*spacing_nm
  zs = zs[optical_mask]*spacing_nm
  '''
  nOpticallyActiveVacancies = np.ones(np.count_nonzero(optical_mask), dtype=np.int32)

  return np.asarray(xs),np.asarray(ys),np.asarray(zs),nOpticallyActiveVacancies

#################
##TRACK ROTATOR##
#################
#Takes lists of track coordinates (xs,ys,zs) and a desired rotation direction (given by u,v,w - we check for normalization inside)
#Returns track locations rotated to that direction. 
#The events from TRIM were all thrown in the (1,0,0) direction.
@njit
def getRotatedCoords(items):
    
    us, vs, ws, xs, ys, zs = items

    sinThetaCutoff = 0.00000174532
    n = len(xs)

    xs_out = np.empty(n, dtype=np.float32)
    ys_out = np.empty(n, dtype=np.float32)
    zs_out = np.empty(n, dtype=np.float32)

    # Skip rotation if aligned with x-axis
    cosTheta = us
    sinTheta = np.sqrt(1 - cosTheta * cosTheta)
    if sinTheta < sinThetaCutoff:
        return xs, ys, zs

    # Rotation axis (1,0,0) x (u,v,w)
    kx = 0.
    ky = float(ws)
    kz = float(-vs)
    k_norm = np.sqrt(ky*ky + kz*kz)
    ky /= k_norm
    kz /= k_norm

    for i in range(n):
      vx, vy, vz = xs[i], ys[i], zs[i]

      # v dot k
      dot = vy * ky + vz * kz

      # k cross v
      cross_x = 0
      cross_y = vz * kx - vx * kz  # = -vx * kz
      cross_z = vx * ky - vy * kx  # = vx * ky

      # Rodrigues
      xs_out[i] = vx * cosTheta + cross_x * sinTheta + kx * dot * (1 - cosTheta)
      ys_out[i] = vy * cosTheta + cross_y * sinTheta + ky * dot * (1 - cosTheta)
      zs_out[i] = vz * cosTheta + cross_z * sinTheta + kz * dot * (1 - cosTheta)

    return xs_out, ys_out, zs_out

###########
##MAIN FN##
###########
def trackProcessor(config):

  #Calculate volume we're imaging
  xmin_um = -config.crystal_dims_cm[0]*1e4 / 2.
  xmax_um = config.crystal_dims_cm[0]*1e4 / 2.
  ymin_um = -config.crystal_dims_cm[1]*1e4 / 2.
  ymax_um = config.crystal_dims_cm[1]*1e4 / 2.
  zmin_um = -config.crystal_dims_cm[2]*1e4 / 2.
  zmax_um = config.crystal_dims_cm[2]*1e4 / 2.

  crystal_volume_cm3 = config.crystal_dims_cm[0]*config.crystal_dims_cm[1]*config.crystal_dims_cm[2]
  
  #Will hold our tracks:
  tracks=[]
  trackID=0
  #Holds sampled events
  sampled_eventIDs = []
  sampled_energies_MeV = []
  sampled_pdg_codes = []
  sampled_origins_x_nm = []
  sampled_origins_y_nm = []
  sampled_origins_z_nm = []
  sampled_us = []
  sampled_vs = []
  sampled_ws = []
  sampled_sources = []
  sampled_codes = []

  #Loop through MC files, building up list of sampled particles
  for simInfo in config.MCSimInfos:
    sim = dataLoader.loadMCSim(simInfo)

    #Determine how many events to generate
    events_to_gen = int(round(simInfo.events_per_cm3_per_day * config.run_time_days * crystal_volume_cm3))
    print(f"Generating {events_to_gen} events for sim {simInfo.label}")

    #Sample events_to_gen histories from MC sim
    unique_historyNums = np.unique(sim["historyNum"])
    sampled_historyNums = np.random.choice(unique_historyNums,events_to_gen)
    
    #Step through sampled events, generating positions and loading mc sim quantites into lists
    for ievent,historyNum in enumerate(sampled_historyNums):
      #Get all indices corresponding to this history number
      sampled_indices = np.where(sim["historyNum"] == historyNum)[0]

      #Generate positions for events randomly - TODO: option to use actual if 'from_mc' selected
      x_nm = np.random.uniform(-config.crystal_dims_cm[0]/2., config.crystal_dims_cm[0]/2.)*1e7
      y_nm = np.random.uniform(-config.crystal_dims_cm[1]/2., config.crystal_dims_cm[1]/2.)*1e7
      z_nm = np.random.uniform(-config.crystal_dims_cm[2]/2., config.crystal_dims_cm[2]/2.)*1e7

      #Store sampled quantities, positions
      for idx in sampled_indices:
        sampled_eventIDs.append(ievent)
        sampled_energies_MeV.append(sim["energies_MeV"][idx])
        sampled_pdg_codes.append(sim["pdgCodes"][idx])
        sampled_us.append(sim["us"][idx])
        sampled_vs.append(sim["vs"][idx])
        sampled_ws.append(sim["ws"][idx])
        sampled_origins_x_nm.append(x_nm)
        sampled_origins_y_nm.append(y_nm)
        sampled_origins_z_nm.append(z_nm)
        sampled_sources.append(simInfo.label)
        sampled_codes.append(sim["code"][idx])

  #Convert sampled lists to numpy arrays
  sampled_eventIDs = np.array(sampled_eventIDs)
  sampled_energies_MeV = np.array(sampled_energies_MeV)
  sampled_pdg_codes    = np.array(sampled_pdg_codes)
  sampled_us           = np.array(sampled_us)
  sampled_vs           = np.array(sampled_vs)
  sampled_ws           = np.array(sampled_ws)
  sampled_origins_x_nm = np.array(sampled_origins_x_nm)
  sampled_origins_y_nm = np.array(sampled_origins_y_nm)
  sampled_origins_z_nm = np.array(sampled_origins_z_nm)
  sampled_sources = np.array(sampled_sources)
  sampled_codes = np.array(sampled_codes,dtype=int)

  #Determine which trim files we need to step through
  unique_pdg_codes = list(np.unique(sampled_pdg_codes))

  #Step through trim files one particle at a time
  for pdgCode in unique_pdg_codes:
    if pdgCode in config.TrimPDGCodes:

      #Get the correct trim sim
      trimInfo = config.TrimSimInfos[config.TrimPDGCodes.index(pdgCode)]

      #Load data
      trimSim = dataLoader.loadTrimSim(trimInfo,config.loadIntoMemory)

      #Get all sampled corresponding to this PDG code
      if not config.select_only_code is None:
        mask = ((sampled_pdg_codes==pdgCode) & (sampled_codes == config.select_only_code))
      else:
        mask = (sampled_pdg_codes==pdgCode)
        
      if not np.any(mask):
         continue
         
      eventIDs = sampled_eventIDs[mask]
      energies_MeV = sampled_energies_MeV[mask]
      us = sampled_us[mask]
      vs = sampled_vs[mask]
      ws = sampled_ws[mask]
      origins_x_nm = sampled_origins_x_nm[mask]
      origins_y_nm = sampled_origins_y_nm[mask]
      origins_z_nm = sampled_origins_z_nm[mask]
      sim_sources = sampled_sources[mask]
      print(f"Loading {len(energies_MeV)} events for {pdgCode}")

      #Get indices in the trim file of tracks with energies corresponding to sampled energies
      trim_indices = get_trim_indices(trimSim,energies_MeV) 

      #There may be events we could not sample a trim track for (energy out of range). Remove these
      good_sampling_mask = np.array([idx is not None for idx in trim_indices])
      eventIDs = eventIDs[good_sampling_mask]
      energies_MeV = energies_MeV[good_sampling_mask]
      us = us[good_sampling_mask]
      vs = vs[good_sampling_mask]
      ws = ws[good_sampling_mask]
      origins_x_nm = origins_x_nm[good_sampling_mask]
      origins_y_nm = origins_y_nm[good_sampling_mask]
      origins_z_nm = origins_z_nm[good_sampling_mask]
      sim_sources = sim_sources[good_sampling_mask]
      trim_indices = np.array(trim_indices)[good_sampling_mask]

      #Get physical tracks based on these indices
      trim_tracks = get_trim_tracks(trimSim,trim_indices)

      #Step through tracks, getting the xs, ys, zs, nVacancies, and energies
      for i in tqdm.tqdm(range(len(trim_tracks["xs_nm"]))):
        track_xs = trim_tracks["xs_nm"][i]
        track_ys = trim_tracks["ys_nm"][i]
        track_zs = trim_tracks["zs_nm"][i]
        '''
        plt.hist2d(track_xs, track_ys)
        plt.scatter(track_xs,track_ys)
        plt.colorbar()
        #plt.xlim(0,100000)
        #plt.ylim(-1000,1000)
        plt.show()
        plt.savefig(f"track_{i}.png",dpi=100)
        '''
        nVacancies = trim_tracks["nVacancies"][i]
        displacedAtoms_Z = trim_tracks["displacedAtoms_Z"][i]

        genOpticalTrack(track_xs,track_ys,track_zs,displacedAtoms_Z)
        if len(track_xs)==0:
           continue
        
        track_energy = trim_tracks["energies"][i]

        #Ensure vectors normalized
        u = us[i]
        v = vs[i]
        w = ws[i]
        norm = np.sqrt(u**2 + v**2 + w**2)
        if norm == 0:
          norm = 1
        u = u/norm
        v = v/norm
        w = w/norm

        #Store these in track objects
        tracks.append(TrackObj(eventID=eventIDs[i],trackID=trackID,pdgCode=pdgCode,sourceSim = sim_sources[i],
          origin_x_nm=origins_x_nm[i],origin_y_nm=origins_y_nm[i],origin_z_nm=origins_z_nm[i],
          recoil_energy_MeV=track_energy,
          u=u,v=v,w=w,
          track_xs_nm=track_xs,track_ys_nm=track_ys,track_zs_nm=track_zs,
          track_nVacancies=nVacancies))
        trackID+=1
        
      dataLoader.flushAndCloseTrimSim(trimSim)
    else:
      print(f"No TRIM file for pdg_code {pdgCode} supplied")

  #Rotate trim tracks
  print("Rotating trim tracks...")
  '''
  for t in tracks:
    plt.hist2d(t.track_xs_nm, t.track_ys_nm)
    plt.scatter(t.track_xs_nm,t.track_ys_nm)
    plt.colorbar()
    #plt.xlim(0,100000)
    #plt.ylim(-1000,1000)
    plt.show()
  '''
  
  p = multiprocessing.Pool(config.nThreads)
  items = [(t.u, t.v, t.w, t.track_xs_nm, t.track_ys_nm, t.track_zs_nm) for t in tracks]
  results = list(tqdm.tqdm(p.imap(getRotatedCoords,items,chunksize=50),total=len(items),disable=False))
  p.close()
  p.join()
  for track, (xs, ys, zs) in zip(tracks, results):
    
    track.track_xs_nm = xs
    track.track_ys_nm = ys
    track.track_zs_nm = zs
  
  print("Rotated TRIM tracks to match directions")

  #Apply offsets to put tracks in the correct position
  for t in tracks:
      t.offset_inplace()
  print("Applied track offsets.")

  #Clip all tracks to image bounds
  xmin_nm = xmin_um * 1000
  xmax_nm = xmax_um * 1000
  ymin_nm = ymin_um * 1000
  ymax_nm = ymax_um * 1000
  zmin_nm = zmin_um * 1000
  zmax_nm = zmax_um * 1000
  # Filter in place: only keep tracks with points in the image volume
  tracks = [t for t in tracks if t.clip_to_image(xmin_nm, xmax_nm, ymin_nm, ymax_nm, zmin_nm, zmax_nm)]
  print(f"{len(tracks)} tracks remain after offset and clipping.")

  #Compute track lengths
  for t in tracks:
     t.calc_track_length()

  #Store track data in output tree
  tree = treeUtils.TreeObject(config.output_prefix)
  for track in tracks:
     nVacancies_total = np.sum(track.track_nVacancies)
     sourceSim = track.sourceSim[0]

     tree.add_event(eventID = track.eventID,pdgCode=track.pdgCode,sourceSim = sourceSim,
                    ionEnergy_MeV = track.recoil_energy_MeV,depositedEnergy_MeV=0, #TODO
                    x_nm=track.origin_x_nm,y_nm=track.origin_y_nm,z_nm=track.origin_z_nm,
                    u=track.u,v=track.v,w=track.w,
                    nVacancies=nVacancies_total,
                    trackLength_nm=track.trackLength_nm)
  tree.write()

  return tracks
