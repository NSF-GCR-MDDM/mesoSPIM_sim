from numba import njit
import numpy as np
import multiprocessing
import tqdm
import uproot as up

class TrackObj:
  def __init__(self,*,pdg_code,origin_x_nm,origin_y_nm,origin_z_nm,recoil_energy_MeV,u,v,w,
              track_xs_nm,track_ys_nm,track_zs_nm,track_nVacancies):
    self.pdg_code = pdg_code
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
                 
################
##TRIM SAMPLER##
################
#Samples TRIM simulation file to pull up tracks within energy_width_MeV of the MC particles energy
def get_trim_indices(trim_sim,mc_energies_MeV,energy_width_MeV=0.002):
  sampledIndices = []
  if trim_sim.isSorted:
    # Vectorized window boundaries for efficiency
    E_lows = mc_energies_MeV - energy_width_MeV
    E_highs = mc_energies_MeV + energy_width_MeV

    # Get bounds encapsulating energy +- energy_width_MeV for all events
    i_starts = np.searchsorted(trim_sim.energies_MeV, E_lows, side="left")
    i_ends   = np.searchsorted(trim_sim.energies_MeV, E_highs, side="right")

    # Loop through energies window ranges
    for idx,mc_energy_MeV in enumerate(mc_energies_MeV):
      # No matching TRIM event
      if i_starts[idx] >= i_ends[idx]:
        print(f"No trim energy found for TRIM file for {trim_sim.pdg_code} at {mc_energy_MeV} MeV")
        sampledIndices.append(None)
        continue

      # Get a random entry within bounds
      i = np.random.randint(i_starts[idx], i_ends[idx])
      sampledIndices.append(i)
  else:
    # Loop through MC energies:
    for energy in mc_energies_MeV:
      # Get indices within energy +- energy_width_MeV
      indices = np.where((trim_sim.energies_MeV >= energy - energy_width_MeV) &
                         (trim_sim.energies_MeV <= energy + energy_width_MeV))[0]
      # No matching TRIM event
      if indices.size == 0:
        print(f"No trim energy found for TRIM file for {trim_sim.pdg_code} at {energy} MeV")
        sampledIndices.append(None)
        continue
      # Get a random entry within bounds
      i = np.random.choice(indices)
      sampledIndices.append(i)
  return sampledIndices

def get_trim_tracks(trim_sim, indices):
    return {
      "xs_nm":      [trim_sim.xs_nm_dset[i] for i in indices],
      "ys_nm":      [trim_sim.ys_nm_dset[i] for i in indices],
      "zs_nm":      [trim_sim.zs_nm_dset[i] for i in indices],
      "nVacancies": [trim_sim.nVacs_dset[i] for i in indices],
      "energies":   [trim_sim.energies_MeV[i] for i in indices],
    }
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
  #Calculate volume we're imaging TODO: This isn't that generic if we're talking TEM images, for example. May want to change var name
  xmin_um = -config.image_size_pixels[0]*config.pixel_size_um/2.
  xmax_um = config.image_size_pixels[0]*config.pixel_size_um/2.
  ymin_um = -config.image_size_pixels[1]*config.pixel_size_um/2.
  ymax_um = config.image_size_pixels[1]*config.pixel_size_um/2.
  zmin_um = -config.num_slices_z/2.*config.slice_depth_um
  zmax_um = config.num_slices_z/2.*config.slice_depth_um

  crystal_volume_cm3 = config.crystal_dims_cm[0]*config.crystal_dims_cm[1]*config.crystal_dims_cm[2]
  
  #Will hold our tracks:
  tracks=[]

  #Loop through MC files:
  for sim in config.MC_sims:
    events_to_gen = int(round(sim.events_per_cm3_per_day * config.run_time_days * crystal_volume_cm3))
    print(f"Generating {events_to_gen} events for sim {sim.label}")

    #Sample events_to_gen entries from MC sim. Get energies, pdgs, us, vs, ws
    unique_historyNums = np.unique(sim.historyNum)
    sampled_historyNums = np.random.choice(unique_historyNums,events_to_gen)
     
    sampled_energies_MeV = []
    sampled_pdg_codes = []
    sampled_origins_x_nm = []
    sampled_origins_y_nm = []
    sampled_origins_z_nm = []
    sampled_us = []
    sampled_vs = []
    sampled_ws = []
    for historyNum in sampled_historyNums:
      sampled_indices = np.where(sim.historyNum == historyNum)[0]

      #history positions - TODO: option to use actual
      x_nm = np.random.uniform(-config.crystal_dims_cm[0]/2., config.crystal_dims_cm[0]/2.)*1e7
      y_nm = np.random.uniform(-config.crystal_dims_cm[1]/2., config.crystal_dims_cm[1]/2.)*1e7
      z_nm = np.random.uniform(-config.crystal_dims_cm[2]/2., config.crystal_dims_cm[2]/2.)*1e7

      for idx in sampled_indices:
        sampled_energies_MeV.append(sim.energies_MeV[idx])
        sampled_pdg_codes.append(sim.pdg_codes[idx])
        sampled_us.append(sim.us[idx])
        sampled_vs.append(sim.vs[idx])
        sampled_ws.append(sim.ws[idx])
        sampled_origins_x_nm.append(x_nm)
        sampled_origins_y_nm.append(y_nm)
        sampled_origins_z_nm.append(z_nm)

    sampled_energies_MeV = np.array(sampled_energies_MeV)
    sampled_pdg_codes    = np.array(sampled_pdg_codes)
    sampled_us           = np.array(sampled_us)
    sampled_vs           = np.array(sampled_vs)
    sampled_ws           = np.array(sampled_ws)
    sampled_origins_x_nm = np.array(sampled_origins_x_nm)
    sampled_origins_y_nm = np.array(sampled_origins_y_nm)
    sampled_origins_z_nm = np.array(sampled_origins_z_nm)

    #Load trim tracks into lists
    unique_pdg_codes = list(np.unique(sampled_pdg_codes))
    for pdg_code in unique_pdg_codes:
      if pdg_code in config.Trim_pdg_codes:
        mask = (sampled_pdg_codes==pdg_code)
        particle_energies_MeV = sampled_energies_MeV[mask]
        particle_us = sampled_us[mask]
        particle_vs = sampled_vs[mask]
        particle_ws = sampled_ws[mask]
        particle_origins_x_nm = sampled_origins_x_nm[mask]
        particle_origins_y_nm = sampled_origins_y_nm[mask]
        particle_origins_z_nm = sampled_origins_z_nm[mask]
        print(f"Loading {len(particle_energies_MeV)} events for {pdg_code}")

        trim_sim = config.Trim_sims[config.Trim_pdg_codes.index(pdg_code)]

        #Returns a list of lists, where each list are the valid trim indices
        #within width of particle_energies_MeV
        trim_indices = get_trim_indices(trim_sim,particle_energies_MeV)
        good_sampling_mask = np.array([idx is not None for idx in trim_indices])
        particle_energies_MeV = particle_energies_MeV[good_sampling_mask]
        particle_us = particle_us[good_sampling_mask]
        particle_vs = particle_vs[good_sampling_mask]
        particle_ws = particle_ws[good_sampling_mask]
        particle_origins_x_nm = particle_origins_x_nm[good_sampling_mask]
        particle_origins_y_nm = particle_origins_y_nm[good_sampling_mask]
        particle_origins_z_nm = particle_origins_z_nm[good_sampling_mask]
        trim_indices = np.array(trim_indices)[good_sampling_mask]

        trim_tracks = get_trim_tracks(trim_sim,trim_indices)

        for i in tqdm.tqdm(range(len(trim_tracks["xs_nm"]))):
          track_xs = trim_tracks["xs_nm"][i]
          track_ys = trim_tracks["ys_nm"][i]
          track_zs = trim_tracks["zs_nm"][i]
          nVacancies = trim_tracks["nVacancies"][i]
          track_energy = trim_tracks["energies"][i]

          #Ensure vectors normalized
          u = particle_us[i]
          v = particle_vs[i]
          w = particle_ws[i]

          norm = np.sqrt(u**2 + v**2 + w**2)
          if norm == 0:
            norm = 1


          u = u/norm
          v = v/norm
          w = w/norm

          tracks.append(TrackObj(pdg_code=pdg_code,
            origin_x_nm=particle_origins_x_nm[i],origin_y_nm=particle_origins_y_nm[i],origin_z_nm=particle_origins_z_nm[i],
            recoil_energy_MeV=track_energy,
            u=u,v=v,w=w,
            track_xs_nm=track_xs,track_ys_nm=track_ys,track_zs_nm=track_zs,
            track_nVacancies=nVacancies))
      else:
        print(f"No TRIM file for pdg_code {pdg_code} supplied")

  #Rotate TRIM tracks
  for i, t in enumerate(tracks):
    lx, ly, lz = len(t.track_xs_nm), len(t.track_ys_nm), len(t.track_zs_nm)
    if lx != ly or ly != lz:
        print(f"Track {i} length mismatch: xs={lx}, ys={ly}, zs={lz}")

  p = multiprocessing.Pool(config.nThreads)
  items = [(t.u, t.v, t.w, t.track_xs_nm, t.track_ys_nm, t.track_zs_nm) for t in tracks]
  results=list(tqdm.tqdm(p.imap(getRotatedCoords,items,chunksize=50),total=len(items),disable=False))
  p.close()
  p.join()
  for track, (xs, ys, zs) in zip(tracks, results):
    track.track_xs_nm = xs
    track.track_ys_nm = ys
    track.track_zs_nm = zs
  print("Rotated TRIM tracks to match directions")

  for t in tracks:
      t.offset_inplace()
  print("Applied track offsets.")

  # --- Clip all tracks to image bounds ---
  xmin_nm = xmin_um * 1000
  xmax_nm = xmax_um * 1000
  ymin_nm = ymin_um * 1000
  ymax_nm = ymax_um * 1000
  zmin_nm = zmin_um * 1000
  zmax_nm = zmax_um * 1000

  # Filter in place: only keep tracks with points in the image volume
  tracks = [t for t in tracks if t.clip_to_image(xmin_nm, xmax_nm, ymin_nm, ymax_nm, zmin_nm, zmax_nm)]
  print(f"{len(tracks)} tracks remain after offset and clipping.")

  return tracks
