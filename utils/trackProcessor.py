from numba import njit
import numpy as np
import multiprocessing
import tqdm

class TrackObj:
  def __init__(self,pdg_code,origin_x_nm,origin_y_nm,origin_z_nm,recoil_energy_MeV,u,v,w,
              track_xs_nm,track_ys_nm,track_zs_nm,track_nVacancies,trim_energy_MeV):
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
    self.trim_energy_MeV = trim_energy_MeV

  def offset_inplace(self):
      self.track_xs_nm = self.track_xs_nm + self.origin_x_nm
      self.track_ys_nm = self.track_ys_nm + self.origin_y_nm
      self.track_zs_nm = self.track_zs_nm + self.origin_z_nm

  def clip_to_image(self, xmin_nm, xmax_nm, ymin_nm, ymax_nm, zmin_nm, zmax_nm):
      mask = ((self.track_xs_nm >= xmin_nm) & (self.track_xs_nm <= xmax_nm) &
              (self.track_ys_nm >= ymin_nm) & (self.track_ys_nm <= ymax_nm) &
              (self.track_zs_nm >= zmin_nm) & (self.track_zs_nm <= zmax_nm))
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
def sample_trim_track(trim_sim, energy, energy_width_MeV=0.002):
  E_low = energy - energy_width_MeV
  E_high = energy + energy_width_MeV

  if trim_sim.isSorted:
    #Get bounds encapsulating energy +- energy_width_MeV
    i_start = np.searchsorted(trim_sim.energies_MeV, E_low, side="left")
    i_end   = np.searchsorted(trim_sim.energies_MeV, E_high, side="right")
 
    # No matching TRIM event
    if i_start >= i_end:
      print(f"No trim energy found for TRIM file for {trim_sim.pdg_code} at {energy} MeV")
      return None

    #Get a random entry within bounds
    i = np.random.randint(i_start, i_end)
  else:
    indices = np.where((trim_sim.energies_MeV >= E_low) & (trim_sim.energies_MeV <= E_high))[0]
    if indices.size == 0:
      print(f"No trim energy found for TRIM file for {trim_sim.pdg_code} at {energy} MeV")
      return None
    i = np.random.choice(indices)
      
  return trim_sim.xs_nm[i], trim_sim.ys_nm[i], trim_sim.zs_nm[i], trim_sim.nVacancies[i], trim_sim.energies_MeV[i]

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
    kx, ky, kz = 0., ws, -vs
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

    #Sample events_to_gen entries from MC sim. Get energies, pdgs, us, vs, ws
    sampled_indices = np.random.randint(0,sim.pdg_codes.size,events_to_gen)

    sampled_energies_MeV = sim.energies_MeV[sampled_indices]
    sampled_pdg_codes = sim.pdg_codes[sampled_indices]
    sampled_us = sim.us[sampled_indices]
    sampled_vs = sim.vs[sampled_indices]
    sampled_ws = sim.ws[sampled_indices]

    #Generate origins
    sampled_origins_x_nm = np.random.uniform(-config.crystal_dims_cm[0]/2., config.crystal_dims_cm[0]/2., events_to_gen)*1000
    sampled_origins_y_nm = np.random.uniform(-config.crystal_dims_cm[1]/2., config.crystal_dims_cm[1]/2., events_to_gen)*1000
    sampled_origins_z_nm = np.random.uniform(-config.crystal_dims_cm[2]/2., config.crystal_dims_cm[2]/2., events_to_gen)*1000

    #Load trim tracks into lists
    unique_pdg_codes = np.unique(sampled_pdg_codes)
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

        trim_sim = config.Trim_sims[config.Trim_pdg_codes.index(pdg_code)]

        for i,energy in enumerate(particle_energies_MeV):
          result = sample_trim_track(trim_sim, energy)
          if result is None:
            continue

          track_xs, track_ys, track_zs, nVacancies, track_energy = result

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

          tracks.append(TrackObj(pdg_code,
                                 particle_origins_x_nm[i],particle_origins_y_nm[i],particle_origins_z_nm[i],
                                 u,v,w,track_xs,track_ys,track_zs,nVacancies,track_energy))
    else:
      print(f"No TRIM file for pdg_code {pdg_code} supplied")


  #Rotate TRIM tracks
  p = multiprocessing.Pool(config.nThreads)
  items = [(t.u, t.v, t.w, t.xs_nm, t.ys_nm, t.zs_nm) for t in tracks]
  results=list(tqdm.tqdm(p.imap_unordered(getRotatedCoords,items,chunksize=50),total=len(items),disable=False))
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
